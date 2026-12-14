from math import sqrt

from jaxtyping import Float, Bool
import torch
from torch import Tensor
import torch.nn as nn
from einops import einsum, rearrange
from cs336_basics.linear import Linear
from cs336_basics.scaled_dot_product_attention import scaled_dot_product_attention
from cs336_basics.rope import RoPE

class MultiHeadSelfAttention(nn.Module):
    def __init__(self, d_model: int, num_heads: int, rope_instance: RoPE | None = None ,device = None, dtype = None):
        super().__init__()
        self.d_model = d_model
        self.num_heads = num_heads
        self.device = device
        self.dtype = dtype
        self.rope = rope_instance
        
        self.q_proj = Linear(self.d_model, self.d_model, device, dtype)
        self.k_proj = Linear(self.d_model, self.d_model, device, dtype)
        self.v_proj = Linear(self.d_model, self.d_model, device, dtype)
        self.output_proj = Linear(self.d_model, self.d_model, device, dtype)
        
        

    def forward(self, x: Float[Tensor, " ... seq_len d_model"]) -> torch.Tensor:
        
        #
        Q = self.q_proj(x) 
        K = self.k_proj(x)    
        V = self.v_proj(x)
        
        Qh = rearrange(Q, '... q (num_heads d_head) -> ... num_heads q d_head', num_heads=self.num_heads)        
        Kh = rearrange(K, '... keys (num_heads d_head) -> ... num_heads keys d_head', num_heads=self.num_heads)
        Vh = rearrange(V, '... keys (num_heads d_head) -> ... num_heads keys d_head', num_heads=self.num_heads)

        seq_len = x.size(-2)
        if self.rope:
            token_pos = torch.arange(seq_len, device=self.device)
            Qh = self.rope(Qh, token_pos)
            Kh = self.rope(Kh, token_pos)

       # do the mask
       
        mask = torch.ones((seq_len, seq_len), device=self.device)
        mask = torch.triu(mask, 1)
        mask = mask == 0
            
        ret = scaled_dot_product_attention(Qh, Kh, Vh, mask)
        
        merged = rearrange(ret, '... num_heads q d_head -> ... q (num_heads d_head)')
        
        return self.output_proj(merged)
        
