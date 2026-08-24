from dataclass import dataclass
import torch
import torch.nn as nn
from torch.nn import functional as F
import math

class CausalSelfAttention(nn.Module):
    def __init__(self, config):
        super().__init__()
        assert config.n_embed % config.n_head == 0
        # key, query and value projections for all heads in a batch
        self.c_attn = nn.Linear(config.n_embed, 3 * config.n_embed)
        #output projection
        self.c_proj = nn.Linear(config.n_embed, config.n_embed)
        #regularization
        self.n_head = config.n_head
        self.n_embed = config.n_embed
        self.register_buffer("mask", torch.tril(torch.ones(config.block_size, config.block_size))
                             .view(1, 1, config.block_size, config.block_size))

    def forward(self, x):
        B, T, C = x.size()
        # Calculate query, key and values for all heads in a batch 
        qkv = self.c_attn(x)
        # Split into (three) chunks of size n_embed along embedding dimension
        q, k, v = qkv.split(self.n_embed, dim = 2)
        # Move head into a batch dimension:
        q = q.view(B, T, self.n_head, self.n_embed // self.n_head).transpose(-2, -3) #B, nh, T, hs
        k = k.view(B, T, self.n_head, self.n_embed // self.n_head).transpose(-2, -3) #B, nh, T, hs
        v = v.view(B, T, self.n_head, self.n_embed // self.n_head).transpose(-2, -3) #B, nh, T, hs

        # all queries attend to all keys (large (T,T) attention matrix
        att = (q @ k.transpose(-1, -2)) / math.sqrt(k.size(-1)) # B, nh, T, T
        # aply causal mask
        att = att.masked_fill(self.mask[:, :, :T, :T] == 0, float('-inf')) # B, nh, T, T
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
    def __init__():
        super().__init__()
        self.c_fc = nn.Linear(config.n_embed, 4 * config.n_embed)
        self.gelu = nn.GELU(approximate = 'tanh')
        self.c_proj = nn.Linear(4 * config.n_embed, config.n_embed)

    def forward():
        return self.c_proj(self.gelu(self.c_fc(x)))

class Block(nn.Module):
    def __init__(self, config):
        super().__init__()
        self.ln_1 = nn.LayerNorm(config.n_embed)
        self.attn = CausalSelfAttention(config)
        self.ln_2 = nn.LayerNorm(config.n_embed)
        self.mlp = MLP(config)

    def forward(self, x):
        #pre-norm for clean residual stream --> better optimization
        x = x + self.attn(self.ln_1(x))
        x = x + self.mlp(self.ln_2(x))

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
            wte = nn.Embedding((config.vocab_size, config.n_embed))
            wpe = nn.Embedding((config.block_size, config.n_embed))
            h = nn.ModuleList([Block(config) for _ in range(config.n_layer)])
            ln_f = nn.LayerNorm(config.n_embed)
        ))
        self.lm_head = nn.Linear(config.n_embed, config.vocab_size, bias = False )
