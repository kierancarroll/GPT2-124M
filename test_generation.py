import tiktoken
import torch
import torch.nn as nn
from torch.nn import functional as F
from gpt2 import GPT, GPTConfig

num_return_sequences = 5
max_length = 30

device = "cpu"
if torch.cuda.is_available():
    device = "cuda"
elif torch.backends.mps.is_available():
    device = "mps"

print(f"using device: {device}")

model = GPT.from_pretrained('gpt2') #pre-trained model
#model = GPT(GPTConfig()) #randomly intialized model
model.eval()
model.to(device)


enc = tiktoken.get_encoding('gpt2')
#encode string text into tokens
tokens = enc.encode("Hello, I'm Kieran Carroll,") # list of ints
tokens = torch.tensor(tokens, dtype = torch.long) # (9,)
tokens = tokens.unsqueeze(0).repeat(num_return_sequences, 1) # (5, 9)
x = tokens.to(device)

#Generate new text (sampling)!
torch.manual_seed(42)
torch.cuda.manual_seed(42)
while x.size(1) < max_length:
    # no need to keep track of gradients during evaluation
    with torch.no_grad():
        #pass x through model
        logits = model(x) # (B, T, vocab_size)
        # take logits at last position
        logits_last_pos = logits[:, -1, :] # (B, 1, vocab_size)
        #get probabilities
        probs = F.softmax(logits_last_pos, dim = -1) # (B, 1, vocab_size)
        # get topk (k=50) tokens, huggingface default
        topk_probs, topk_indices = torch.topk(probs, 50, dim = -1) # both (B, topk) = (5, 50)
        # sample token from top 50 tokens
        indices = torch.multinomial(topk_probs, 1) # (B, 1)
        # gather corresponding token indices
        new_token_indices = torch.gather(topk_indices, -1, indices)
        #append new tokens to sequences
        x = torch.cat([x, new_token_indices], dim = 1)

#print generated text
print("Testing manual model generation using pretrained weights")
for i in range(num_return_sequences):
    tokens = x[i, :max_length].tolist()
    decoded = enc.decode(tokens)
    print(">", decoded)
