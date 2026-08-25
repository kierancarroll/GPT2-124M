from dataclasses import dataclass
import torch
import torch.nn as nn
from torch.nn import functional as F
import math
import tiktoken
from transformers import GPT2LMHeadModel

device = "cpu"
if torch.cuda.is_available():
    device = "cuda"
elif torch.backends.mps.is_available():
    device = "mps"

print(f"using device: {device}")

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
        self.register_buffer("bias", torch.tril(torch.ones(config.block_size, config.block_size))
                             .view(1, 1, config.block_size, config.block_size))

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

        # all queries attend to all keys (large (T,T) attention matrix
        att = (q @ k.transpose(-1, -2)) / math.sqrt(k.size(-1)) # B, nh, T, T
        # aply causal mask
        att = att.masked_fill(self.bias[:, :, :T, :T] == 0, float('-inf')) # B, nh, T, T
        #convert to probability dist
        att = F.softmax(att, dim = -1) # B, nh, T, T

        #attend to value vectors according to attention pattern
        y = att @ v #B, nh, T, hs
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
        logits = self.lm_head(x) # Shape (B, T, vocab_size)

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

class DataLoaderLite:
    def __init__(self, B, T):
        self.B = B
        self.T = T

        with open('input.txt', 'r') as f:
            text = f.read()

        enc = tiktoken.get_encoding('gpt2')
        self.tokens = enc.encode(text)

        print(f"loaded {len(self.tokens)} tokens!")
        print(f"1 epoch is {len(self.tokens) // (B*T)} batches")

        # current batch step
        self.current_step = 0

    def next_batch(self):
        B, T = self.B, self.T
        batch = torch.tensor(self.tokens[self.current_step:self.current_step + B*T+1])
        x_batch = batch[:-1].view(B, T) #inputs
        y_batch = batch[1:].view(B, T) #targets

        #advance current position in text.
        # not by B*T+1 since last token wasn't trained on yet, only used as target (for last pos of training)
        self.current_step += B*T 

        # if run out of bounds (within last B*T tokens of seq), cant form batch anymore (need B*T+1 tokens for that), so reset.
        # might ignore the last up to B*T tokens of text for training, but it is what it is
        if  self.current_step + B*T + 1 > len(self.tokens):
            self.current_step = 0

        return x_batch, y_batch

torch.manual_seed(2003)
if torch.cuda.is_available():
    torch.cuda.manual_seed(2003)

train_loader = DataLoaderLite(4, 32)

#run input through model
model = GPT(GPTConfig())
model.to(device)
optimizer = torch.optim.AdamW(model.parameters(), lr = 3e-4)
for i in range(50):
    x, y = train_loader.next_batch()
    x, y = x.to(device), y.to(device )
    optimizer.zero_grad()
    logits, loss = model(x, y)
    loss.backward()
    optimizer.step()
    print(f"step: {i}, loss: {loss.item()}") #.item() moves the number(s) to cpu and makes it float
