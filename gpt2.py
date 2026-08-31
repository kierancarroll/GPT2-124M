from dataclasses import dataclass
import torch
import torch.nn as nn
from torch.nn import functional as F
import math
import tiktoken
from transformers import GPT2LMHeadModel
import time
import inspect
import numpy as np
import os
from hellaswag import render_example, iterate_examples
from torch.utils.tensorboard import SummaryWriter
from torch.distributed import init_process_group, destroy_process_group
from torch.nn.parallel import DistributedDataParallel as DDP
import torch.distributed as dist

class CausalSelfAttention(nn.Module):
    def __init__(self, config):
        super().__init__()
        assert config.n_embd % config.n_head == 0
        # key, query and value projections for all heads in a batch
        self.c_attn = nn.Linear(config.n_embd, 3 * config.n_embd)
        #output projection
        self.c_proj = nn.Linear(config.n_embd, config.n_embd)
        self.c_proj.residual_flag = True
        #regularization
        self.n_head = config.n_head
        self.n_embd = config.n_embd
        # self.register_buffer("bias", torch.tril(torch.ones(config.block_size, config.block_size))
        #                      .view(1, 1, config.block_size, config.block_size))

    def forward(self, x):
        B, T, C = x.size()
        # Calculate query, key and values for all heads in a batch 
        qkv = self.c_attn(x)
        # Split into (three) chunks of size n_embd along embedding dimension
        q, k, v = qkv.split(self.n_embd, dim = 2)
        # Move head into a batch dimension:
        q = q.view(B, T, self.n_head, self.n_embd // self.n_head).transpose(-2, -3) #B, nh, T, hs
        k = k.view(B, T, self.n_head, self.n_embd // self.n_head).transpose(-2, -3) #B, nh, T, hs
        v = v.view(B, T, self.n_head, self.n_embd // self.n_head).transpose(-2, -3) #B, nh, T, hs

        # # Traditional (regular self-attention)
        # # all queries attend to all keys (large (T,T) attention matrix
        # att = (q @ k.transpose(-1, -2)) / math.sqrt(k.size(-1)) # B, nh, T, T
        # # aply causal mask
        # att = att.masked_fill(self.bias[:, :, :T, :T] == 0, float('-inf')) # B, nh, T, T
        # #convert to probability dist
        # att = F.softmax(att, dim = -1) # B, nh, T, T
        # #attend to value vectors according to attention pattern
        # y = att @ v #B, nh, T, hs

        # Flash attention: more FLOPS, but much more efficient with moving memory to and from HBM by never materializing 
        # the TxT attention matrix and using an online normalization trick for softmax calculation.
        # Essentially an algorithmic rewrite of the 4 steps above to produce one faster fused kernel.
        # Sped up training by another 50%
        y = F.scaled_dot_product_attention(q, k, v, is_causal=True)

        # move heads side by side again
        y = y.transpose(1,2).contiguous().view(B, T, C)

        #output projeciton (mix heads info)
        out  = self.c_proj(y)

        return out



class MLP(nn.Module):
    def __init__(self, config):
        super().__init__()
        self.c_fc = nn.Linear(config.n_embd, 4 * config.n_embd)
        self.gelu = nn.GELU(approximate = 'tanh')
        self.c_proj = nn.Linear(4 * config.n_embd, config.n_embd)
        self.c_proj.residual_flag = True

    def forward(self, x):
        return self.c_proj(self.gelu(self.c_fc(x)))

class Block(nn.Module):
    def __init__(self, config):
        super().__init__()
        self.ln_1 = nn.LayerNorm(config.n_embd) #already initialized inline with gpt2 paper
        self.attn = CausalSelfAttention(config)
        self.ln_2 = nn.LayerNorm(config.n_embd) #already initialized inline with gpt2 paper
        self.mlp = MLP(config)

    def forward(self, x):
        #pre-norm for clean residual stream --> better optimization
        x = x + self.attn(self.ln_1(x))
        x = x + self.mlp(self.ln_2(x))
        return x

@dataclass
class GPTConfig:
    block_size: int = 1024 # max seq length
    vocab_size: int = 50257 # num tokens: 50,000 byte pair merges, 256 bytes tokens + 1 <|endoftext|> token
    n_layer: int = 12 # number of layers
    n_head: int = 12 # number of heads
    n_embd: int = 768 # embedding dimension

class GPT(nn.Module):
    def __init__(self, config):
        super().__init__()
        self.config = config
        self.transformer = nn.ModuleDict(dict(
            wte = nn.Embedding(config.vocab_size, config.n_embd),
            wpe = nn.Embedding(config.block_size, config.n_embd),
            h = nn.ModuleList([Block(config) for _ in range(config.n_layer)]),
            ln_f = nn.LayerNorm(config.n_embd) 
        ))
        self.lm_head = nn.Linear(config.n_embd, config.vocab_size, bias = False )

        # weight sharing between token input embeddings and output classifier embeddings following original gpt2 implementation:
        #note this saves 768*50257 = 39 million params which is 30% of all model params
        # so this might lead to better performance since if you dont train the model long enough, you train less parameters so in that time
        # they can be optimized better since you are more efficient since you use them twice so double the amount of gradient signals
        self.transformer.wte.weight = self.lm_head.weight

        # init weights
        self.apply(self.__init__weights) 

    def __init__weights(self, module):
        if isinstance(module, nn.Linear):
            std = 0.02 #0.02 is roughly inline with Xavier intialization for the gpt2 series model sizes
            if hasattr(module, 'residual_flag'):
                #scale std of weights in proj right before residual addition down by 1/sqrt(# residual additions), 
                # to prevent std from blowing up due to residual additions
                std *= (2 * self.config.n_layer) ** -0.5
            torch.nn.init.normal_(module.weight, mean = 0.0, std=std) 
            if module.bias is not None:
                torch.nn.init.zeros_(module.bias)
        elif isinstance(module, nn.Embedding):
            torch.nn.init.normal_(module.weight, mean = 0.0, std=0.02)

    def forward(self, x, y = None):
        # x is a batch of token indices of shape (B, T), Y are ground truth labels of shape (B, T)
        B, T = x.size() 
        assert T <= self.config.block_size, f"Input cannot be longer than {self.config.block_size} tokens"

        # token and positional embeddings
        positions = torch.arange(0, T, dtype = torch.long, device = x.device) # Shape (T,)
        x = self.transformer['wte'](x) # Shape (B, T, n_embd)
        pos_embeddings = self.transformer['wpe'](positions) # Shape (T, n_embd)
        x = x + pos_embeddings # Pos embeddings broadacast to (B, T, n_embd) and then add

        #send input through all transformer blocks
        for block in self.transformer['h']:
            x = block(x) # Shape (B, T, n_embd)

        #send input throught final layer norm and classifier head
        x = self.transformer['ln_f'](x) # Shape (B, T, n_embd)
        # print(f" final x num elements: {x.numel()}")
        logits = self.lm_head(x) # Shape (B, T, vocab_size)
        # print(f" final logits num elements: {logits.numel()}")

        loss = None
        if y is not None:
            loss = F.cross_entropy(logits.view(-1, self.config.vocab_size), y.flatten())

        return logits, loss

    @classmethod
    def from_pretrained(cls, model_type):
        """Loads pretrained GPT-2 model weights from huggingface"""
        assert model_type in {'gpt2', 'gpt2-medium', 'gpt2-large', 'gpt2-xl'}
        print(f"loading weights from pretrained gpt: {model_type}")

        # n_layer, n_head and n_embd are determined from model_type
        config_args = {
            'gpt2':         dict(n_layer=12, n_head=12, n_embd=768),  # 124M params
            'gpt2-medium':  dict(n_layer=24, n_head=16, n_embd=1024), # 350M params
            'gpt2-large':   dict(n_layer=36, n_head=20, n_embd=1280), # 774M params
            'gpt2-xl':      dict(n_layer=48, n_head=25, n_embd=1600), # 1558M params
        }[model_type]
        config_args['vocab_size'] = 50257 # always 50257 for GPT model checkpoints
        config_args['block_size'] = 1024 # always 1024 for GPT model checkpoints
        # create a from-scratch initialized minGPT model
        config = GPTConfig(**config_args)
        model = GPT(config)
        sd = model.state_dict()
        sd_keys = sd.keys()
        sd_keys = [k for k in sd_keys if not k.endswith('.attn.bias')] # discard this mask / buffer, not a param

        # init a huggingface/transformers model
        model_hf = GPT2LMHeadModel.from_pretrained(model_type)
        sd_hf = model_hf.state_dict()

        # copy while ensuring all of the parameters are aligned and match in names and shapes
        sd_keys_hf = sd_hf.keys()
        sd_keys_hf = [k for k in sd_keys_hf if not k.endswith('.attn.masked_bias')] # ignore these, just a buffer
        sd_keys_hf = [k for k in sd_keys_hf if not k.endswith('.attn.bias')] # same, just the mask (buffer)
        transposed = ['attn.c_attn.weight', 'attn.c_proj.weight', 'mlp.c_fc.weight', 'mlp.c_proj.weight']
        # basically the openai use a "Conv1D" module, but we only want to use a regular Linear
        # this means that we have to transpose these weights when we import them
        assert len(sd_keys_hf) == len(sd_keys), f"mismatched keys: {len(sd_keys_hf)} != {len(sd_keys)}"
        for k in sd_keys_hf:
            if any(k.endswith(w) for w in transposed):
                # special treatment for the Conv1D weights we need to transpose
                assert sd_hf[k].shape[::-1] == sd[k].shape
                with torch.no_grad():
                    sd[k].copy_(sd_hf[k].t())
            else:
                # copy over the other parameters
                assert sd_hf[k].shape == sd[k].shape
                with torch.no_grad():
                    sd[k].copy_(sd_hf[k])

        return model
    
    def configure_optimizer(self, weight_decay, learning_rate, device_type):
        # all params that require grad (those that don't don't need to be optimized)
        param_dict = {pn: p for pn, p in self.named_parameters() if p.requires_grad}

        #create param groups, >=2d weight tensors decayed, 1d not.
        #i.e. matmuls & embedding params decayed, while biases and layernorm not.
        params_decayed = [p for _, p in param_dict.items() if p.dim() >= 2]
        params_not_decayed = [p for _, p in param_dict.items() if p.dim() < 2]
        optim_groups = [
            {'params': params_decayed, 'weight_decay' : weight_decay},
            {'params': params_not_decayed, 'weight_decay' : 0}
        ]

        number_decayed_params = sum(p.numel() for p in params_decayed)
        number_not_decayed_params = sum(p.numel() for p in params_not_decayed)
        if master_process:
            print(f"number of decayed param tensors: {len(params_decayed)}, containing {number_decayed_params} total params")
            print(f"number of not decayed param tensors: {len(params_not_decayed)}, containing {number_not_decayed_params} total params")

        # Make AdamW optimizer: does weight decay decoupled from gradient so that weight decay effect isn't influenced by
        # the moving exponential averages of gradient (Adam's per parameter normalization), 
        # but remains an independent, uniform shrink the weights operation.
        # Use fused AdamW if possible which instead of looping over all param tensors and launching a kernel for each to update its weights,
        # it combines them all into 1 fused kernel to update them all together.

        fused_available = 'fused' in inspect.signature(torch.optim.AdamW).parameters
        use_fused = fused_available and device_type == "cuda"
        if master_process:
            print(f"using fused AdamW: {use_fused}")
        optimizer = torch.optim.AdamW(optim_groups, lr=learning_rate, betas=(0.9, 0.95), eps=1e-8, fused=use_fused)

        return optimizer

def load_shard(filename):
    numpy_tensor = np.load(filename)
    pytorch_tensor = torch.tensor(numpy_tensor).long() #expected format for layers above
    return pytorch_tensor
    
class DataLoaderLite:
    def __init__(self, B, T, ddp_global_rank, num_processes, split):
        self.B = B
        self.T = T
        self.ddp_global_rank = ddp_global_rank
        self.num_processes = num_processes

        shards_list = os.listdir("edu_fineweb10B")
        shards = sorted([s for s in shards_list if split in s])
        shards = [os.path.join("edu_fineweb10B", s) for s in shards]
        self.shards = shards

        assert (len(shards) > 0), f"no shards found with split {split}"

        # current batch step
        self.current_shard = 0
        self.tokens = load_shard(self.shards[self.current_shard])
        self.current_pos = B * T * ddp_global_rank

    def reset(self):
        self.current_pos = self.B * self.T * self.ddp_global_rank
        if self.current_shard != 0 or not hasattr(self, 'tokens'):
            self.current_shard = 0
            self.tokens = load_shard(self.shards[self.current_shard])


    def next_batch(self):
        B, T, ddp_global_rank, num_processes = self.B, self.T, self.ddp_global_rank, self.num_processes
        batch = self.tokens[self.current_pos:self.current_pos + B*T+1]
        x_batch = batch[:-1].view(B, T) #inputs
        y_batch = batch[1:].view(B, T) #targets

        #advance current position in text.
        # not by B*T+1 since last token wasn't trained on yet, only used as target (for last pos of training)
        self.current_pos += B*T*num_processes

        # if run out of bounds (within last B*T tokens of seq), cant form batch anymore (need B*T+1 tokens for that), so reset.
        # might ignore the last up to B*T tokens of text for training, but it is what it is
        if  self.current_pos + B*T*num_processes + 1 > len(self.tokens):
            self.current_shard = (self.current_shard + 1) % len(self.shards)
            self.tokens = load_shard(self.shards[self.current_shard])
            self.current_pos = B*T*ddp_global_rank

        return x_batch, y_batch

def get_lr(step):
    # 1). Linear warmup for warmup_steps steps
    if step < warmup_steps:
        return max_lr*(step+1) / warmup_steps
    # 2) if it > lr_decay_iters, return min learning rate
    # never reached now: lr decays through out entire training process (after linear warmup)
    if step > max_steps:
        return min_lr
    # 3) in between, use cosine decay down to min learning rate
    decay_ratio = (step - warmup_steps) / (max_steps - warmup_steps)
    assert 0 <= decay_ratio <= 1
    coeff = 0.5 * (1.0 + math.cos(math.pi * decay_ratio)) # coeff starts at 1 and goes to 0
    return min_lr + coeff * (max_lr - min_lr)

# helper function for HellaSwag eval
# takes tokens, mask, and logits, returns the index of the completion with the lowest loss
def get_most_likely_row(tokens, mask, logits):
    # evaluate the autoregressive loss at all positions
    shift_logits = (logits[..., :-1, :]).contiguous()
    shift_tokens = (tokens[..., 1:]).contiguous()
    flat_shift_logits = shift_logits.view(-1, shift_logits.size(-1))
    flat_shift_tokens = shift_tokens.view(-1)
    shift_losses = F.cross_entropy(flat_shift_logits, flat_shift_tokens, reduction='none')
    shift_losses = shift_losses.view(tokens.size(0), -1)
    # now get the average loss just for the completion region (where mask == 1), in each row
    shift_mask = (mask[..., 1:]).contiguous() # we must shift mask, so we start at the last prompt token
    masked_shift_losses = shift_losses * shift_mask
    # sum and divide by the number of 1s in the mask
    sum_loss = masked_shift_losses.sum(dim=1)
    avg_loss = sum_loss / shift_mask.sum(dim=1)
    # now we have a loss for each of the 4 completions
    # the one with the lowest loss should be the most likely
    pred_norm = avg_loss.argmin().item()
    return pred_norm

# ------------------------------------------- Training Run ! ------------------------------------------- #
start_time = time.time()

# set up DDP (distributed data parallel).
# torchrun command sets the env variables RANK, LOCAL_RANK, and WORLD_SIZE
ddp = int(os.environ.get('RANK', -1)) != -1 # is this a ddp run?
if ddp:
    assert torch.cuda.is_available(), "CUDA must be available for DDP"
    init_process_group(backend='nccl')
    ddp_global_rank = int(os.environ['RANK'])
    ddp_local_rank = int(os.environ['LOCAL_RANK'])
    ddp_world_size = int(os.environ['WORLD_SIZE'])
    device = f'cuda:{ddp_local_rank}'
    torch.cuda.set_device(device=device)
    master_process = (ddp_global_rank == 0) # this process will do printing, logging, checkpointing etc.

else:
    ddp_global_rank = 0
    ddp_local_rank = 0
    ddp_world_size = 1
    master_process = True
    device = "cpu"
    if torch.cuda.is_available():
        device = "cuda"
    elif torch.backends.mps.is_available():
        device = "mps"

    print(f"using device: {device}")

device_type = 'cuda' if device.startswith('cuda') else 'cpu'

if master_process:
    print(f"Using {ddp_world_size} gpu's for training!")

torch.manual_seed(2003)
if torch.cuda.is_available():
    torch.cuda.manual_seed(2003)

max_steps = 50 #number of batches to process

total_tokens_in_batch = 524288 # nice number: 2**19 ~0.5M
B = 16 # micro batch size
T = 1024 # sequence length in batch

assert total_tokens_in_batch % (B*T*ddp_world_size) == 0, "Total tokens in one batch should fit in exact number of smaller batches over gpu's."
grad_accum_steps = total_tokens_in_batch // (B*T*ddp_world_size)

if master_process:
    print(f" Total desired batchsize is {total_tokens_in_batch} tokens.")
    print(f"Running {grad_accum_steps} micro batches in one full macro batch on a single gpu.")

train_loader = DataLoaderLite(B, T, ddp_global_rank, ddp_world_size, split="train")
val_loader = DataLoaderLite(B, T, ddp_global_rank, ddp_world_size, split="val")

# load gpt2 tokenizer for encoding/decoding
enc = tiktoken.get_encoding('gpt2')

#utilize tensor cores in gpu to make matrix multiplications up to 8x faster by using TP32 instead of FP32
#training speed up is only 25% tho, since all numbers are still being stored as FP32 and 
# it takes way too long to ship them all around the GPU, so we're still memory bound (bandwith bottleneck)
# only line of code needed, can leave all variables in FP32: makes it faster and slightly more approximate
torch.set_float32_matmul_precision('high')

# Set vocab size to 50304, since much nicer number than 50257 (divisible by 2,4,,8,16,32,64 and 128), 
# performs more calculations and a little bit more memory but riughly 7/8% speed up. 
# This is since in CUDA many kernels use block tiles, meaning calculations are done in chunks of powers of 64.
# If calculation doesn't nicely fit in, boundary kernels kick in to do last part but they are very inefficient. 
# The network learns to drive the logits of the additional tokens to -inf, to give them all zero probability. 
# Note this is the same for other tokens of the tokenizer that aren't present in the NN's trainin data.
model = GPT(GPTConfig(vocab_size=50304))
model.to(device)

# torch.compile gives more than 2x speed up here. 
# Compiles entire network into one object so that it knows in advances what operations are going to be run,
# optimizes this process in efficient code and throws out the inefficient step-by-step python interpreter.
# Secondly it performs kernel fusion. A kernel is the actual low-level function that runs on the GPU (or CPU) 
# to perform one specific computation: e.g., "add two tensors," "matmul two tensors," "apply ReLU."
# When calling a torch function (e.g. matmul), nothing is computed in python, but pytorch dispatches a compiled kernel containing the
# instructions/behavior/plan for what has to happen with what data (written in CUDA C++ for GPU, calling into cuBLASm or regular C++ for CPU).
# The python call is a wrapper that picks the right kernel for the tensor's device and dtype, launches it and returns the result. 
# Note that one GPU kernel is a function that is launched across / executed simultaneously by thousands of GPU cores/threads, 
# each handling its own piece of the data.
# So then, take for example the TanhGELU fcn, comprised of many successive element-wise op. With the regular python interpreter, 
# pytorch steps through this step by step, each time taking the input out of HBM/VRAM, launch a kernel, move it to the GPU SRAM, compute the op, 
# move back to HBM/VRAM and repeat -> a lot of memory moving. Torch.compile compiles (sees) all the code beforehand, 
# so it knows everything that is coming succesively, so it creates one fused kernel, moves the input and all ops to be performed once
# to the GPU, perform all the element wise ops in right order, and move the result back to HBM/VRAM once. --> saves A LOT of memory moving
# so a lot nicer for the memory bandwith.
use_compile = False # torch.compile interferes with HellaSwag eval and Generation.
if use_compile:
    model = torch.compile(model)

if ddp:
    model = DDP(model, device_ids=[ddp_local_rank])
raw_model = model.module if ddp else model #model contains the raw (not wrapped with DDP() model)

max_lr = 6e-4
min_lr = 0.10*max_lr
warmup_steps = 10 # 374e19 (number of warmup tokens in GPT 2 paper) // 2**19 (tokens per step/macro batch)
#is relatively mild since warm up over relatively longer period compared to GPT2 (since they process a total of 300B not 10B tokens)
max_steps = 50 # 10e9 (total unique tokens (do one pass over entire data)) // 2**19 (tokens per step/macro batch)

# optimizer = torch.optim.AdamW(model.parameters(), lr = 3e-4)
optimizer = raw_model.configure_optimizer(weight_decay = 0.1, learning_rate = 6e-4, device_type = device_type)

# create log directory to write log stats to during training 
log_directory = 'log'
log_file = os.path.join(log_directory, f"log.txt")
os.makedirs(log_directory, exist_ok=True)
with open(log_file, "w") as f: #open file so previous contents are erased
    pass

#checkpoint path for logging latest checkpoint in case run fails
checkpoint_path = os.path.join(log_directory, "latest_model_checkpoint.pt")

tb_logdir = os.path.join("tb/runs/run0")
os.makedirs(tb_logdir, exist_ok=True)
writer = SummaryWriter(log_dir=tb_logdir)

for step in range(max_steps):
    t0 = time.time()

    # validation step!
    if (step % 20 == 0) or (step == max_steps - 1):
        model.eval()
        val_loader.reset()
        val_loss_accum = 0
        val_loss_steps = 5 # 8*20 eval steps = 20 * 0.5M tokens processed for eval
        with torch.no_grad():
            for _ in range(val_loss_steps): 
                x, y = val_loader.next_batch()
                x, y = x.to(device), y.to(device)
                with torch.autocast(device_type=device, dtype = torch.bfloat16):
                    logits, loss = model(x, y)
                loss = loss /  val_loss_steps
                val_loss_accum += loss.detach()

        if ddp:
            # take average of all val_loss_accum across processes and then distribute that avg back to all of them
            dist.all_reduce(val_loss_accum, op = dist.ReduceOp.AVG)

        if master_process:
            print(f"Step: {step} | Validation Loss: {val_loss_accum:.4f}")
            writer.add_scalar("validation/loss", val_loss_accum, step)
            with open(log_file, "a") as f:
                f.write(f"Step: {step} | Validation Loss: {val_loss_accum:.4f}\n")

            if (step > 0) and ((step % 20 == 0) or (step == max_steps-1)): #save checkpoint model / final model
                tmp = checkpoint_path + ".tmp"
                checkpoint = {
                    "model": raw_model.state_dict(),
                    "config": model.config,
                    "optimizer": optimizer.state_dict(),
                    "step": step,
                    "val_loss": val_loss_accum.item()
                }
                torch.save(checkpoint, tmp)
                os.replace(tmp, checkpoint_path)

    # Perform HellaSwag validation as well every 250 steps and at the end
    if ((step % 20 == 0) or (step == max_steps - 1)) and (not use_compile):
        model.eval()
        num_correct = 0
        num_total = 0

        for i, example in enumerate(iterate_examples("val")):
            # only process examples where i % ddp_world_size == ddp_rank
            if i % ddp_world_size != ddp_global_rank:
                continue

            _, tokens, mask, label = render_example(example)
            tokens = tokens.to(device)
            mask = mask.to(device)

            # create own prediction for example
            with torch.no_grad():
                with torch.autocast(device_type=device, dtype = torch.bfloat16):
                    logits, loss = model(tokens)   
                pred = get_most_likely_row(tokens, mask, logits)   
            num_total += 1
            num_correct += int(pred == label) 

        if ddp:
            num_total = torch.tensor(num_total, dtype=torch.long, device=device)
            num_correct = torch.tensor(num_correct, dtype=torch.long, device=device)
            dist.all_reduce(num_total, op = dist.ReduceOp.SUM)  
            dist.all_reduce(num_correct, op = dist.ReduceOp.SUM) 
            num_total = num_total.item()
            num_correct = num_correct.item()

        if master_process:
            acc_norm = num_correct / num_total
            print(f"HellaSwag accuracy: {num_correct}/{num_total}={acc_norm:.4f}")
            writer.add_scalar("validation/HellaSwag Accuracy", acc_norm, step)
            with open (log_file, "a") as f:
                f.write(f"Step: {step} | HellaSwag Accuracy: {acc_norm:.4f}\n")
                  

    # Sample some seqs every 250 steps and at the end
    if (step >= 0) and (step % 20 == 0 or step == max_steps - 1) and (not use_compile):
        print("sampling!")
        model.eval()
        num_return_sequences = 5
        max_length = 32

        #encode string text into tokens
        tokens = enc.encode("Hello, I'm a lanuage model,") # list of ints
        tokens = torch.tensor(tokens, dtype = torch.long) # (9,)
        tokens = tokens.unsqueeze(0).repeat(num_return_sequences, 1) # (5, 9)
        x = tokens.to(device)

        #Generate new text (sampling)!
        sample_rng = torch.Generator(device=device)
        sample_rng.manual_seed(42 + ddp_global_rank)
        while x.size(1) < max_length:
            # no need to keep track of gradients during evaluation
            with torch.no_grad():
                #pass x through model
                logits,_ = model(x) # (B, T, vocab_size)
                # take logits at last position
                logits_last_pos = logits[:, -1, :] # (B, 1, vocab_size)
                #get probabilities
                probs = F.softmax(logits_last_pos, dim = -1) # (B, 1, vocab_size)
                # get topk (k=50) tokens, huggingface default
                topk_probs, topk_indices = torch.topk(probs, 50, dim = -1) # both (B, topk) = (5, 50)
                # sample token from top 50 tokens
                indices = torch.multinomial(topk_probs, 1, generator=sample_rng) # (B, 1)
                # gather corresponding token indices
                new_token_indices = torch.gather(topk_indices, -1, indices)
                #append new tokens to sequences
                x = torch.cat([x, new_token_indices], dim = 1)

        #print generated text
        print(f"Step {step} samples:")
        samples = []
        for i in range(num_return_sequences):
            tokens = x[i, :max_length].tolist()
            decoded = enc.decode(tokens)
            print(f"sample {i}:", decoded)
            samples.append(f"process {ddp_global_rank}, sample {i}: {decoded}")
        if master_process:
            writer.add_text("samples", "\n\n".join(samples),  step)

    # training step!
    model.train()
    train_loss_accum = 0
    optimizer.zero_grad()
    # gradient accumulation to allow to process a batch of size 0.5M in one parameter update
    for micro_step in range(grad_accum_steps):
        x, y = train_loader.next_batch()
        x, y = x.to(device), y.to(device)
        # DDP registers backward hooks that trigger all-reduce AVG operation on each parameters gradient as soon as it's computed
        # during the .backward(). Due to gradient accumulation, it would synchronize this across GPU's/Nodes every micro_step,
        # which is unneccessary expensive communication and highly inefficient. Thus, only on last step synchronize gradients.
        if ddp:
            model.require_backward_grad_sync = (micro_step == grad_accum_steps - 1)
        #casts allowed ops down to BF16, more reduced precision but boosts speed by another 20%, since a lot of tensors take up only half the memory
        # so we can move around more tensors at same time (less memory bandwith bottleneck). 
        #now uses BF16 fast multiply track in tensor cores since input in BF16 and still FP32 for accumulation internally, 
        # and then at the end rounds to nearest BF16 to get the op's final output.
        #note that ops that aren't allowed to be autocasted to BF16 (more precision sensitive) and that are FP32,
        # will still get converted to TF32 in tensor cores for still fast processing, by the earlier line.
        with torch.autocast(device_type=device, dtype = torch.bfloat16):
            logits, loss = model(x, y)
        loss = loss /  grad_accum_steps
        train_loss_accum += loss.detach()
        loss.backward()
    if ddp:
        dist.all_reduce(train_loss_accum, op = dist.ReduceOp.AVG)
    norm = torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
    lr = get_lr(step)
    for param_group in optimizer.param_groups:
        param_group['lr'] = lr
    optimizer.step()
    if device_type == 'cuda':
        torch.cuda.synchronize() # double checking to wait for the GPU to finish work
    t1 = time.time()
    dt = (t1 - t0)*1000 # in ms
    tokens_per_sec = (train_loader.B*train_loader.T*grad_accum_steps*ddp_world_size) / (t1 - t0)
    elpased_intermediate = time.time() - start_time # in s
    h, rem = divmod(int(elpased_intermediate), 3600)
    m, s = divmod(int(rem), 60)
    if master_process:
        writer.add_scalar("training/loss", train_loss_accum.item(), step)
        writer.add_scalar("training/gradient norm", norm, step)
        writer.add_scalar("training/tokens_per_sec", tokens_per_sec, step)
        writer.add_scalar("training/step_time (ms)", dt, step)
        print(f"step: {step} | train loss: {train_loss_accum.item()} | lr: {lr:.4e} | norm: {norm:.4f} | step time (ms): {dt:.2f} |"
               f"total training time (ms): {h}h {m}m {s}s ({elpased_intermediate:.1f} s)| tokens/s: {tokens_per_sec}") #.item() moves the number(s) to cpu and makes it float

if ddp:
    #clean up process group nicely
    destroy_process_group()

# autocast mixed precision, TF32 tensor cores, torch.compile, flash attention and using nice numbers sped up training about 5.6x!
# moreover, this allows me to use a batch size of 16 instead of 8 on the L4 GPU.

# Early in training everything is mostly random, and the model mainly just quickly learns biases to ignore the tokens that dont come
# up in the training data (very often) and do use these tokens by increasing/decreasing their base logit (through bias). 
# Since now it's just getting the marginal token distribution right, this is a property of the overall vocabulary freq
# distribution, not any particular example, so the gradients of different examples essentially contain the same information 
# (many similar tokens). Thus, we can use a smaller batch size to get roughly the same gradient signal.
# Later in training the model learns harder, context dependent predictions which are unique per example;
# given this context, which word comes next, rather than these words appear often and these don't. 
# Now gradients of examples point in different directions (uncorrelated), so can use more examples per batch to get full signal.
# Check out Gradient Noise Scale: Bcrit = variance of gradient estimates / gradient magnitude.
# Thus, optimal batch sizes grows during training (and larger for harder tasks & larger models since more uncorrelated, context
# specific signal to learn). This is why batch size warmup is used in LM training: start small since sufficient and compute-efficient,
# and then increase as necessary. I don't use it hear since it complicates batch obtainal a lot. 