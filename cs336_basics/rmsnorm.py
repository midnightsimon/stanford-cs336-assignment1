from math import sqrt

import torch
import torch.nn as nn
from einops import einsum, reduce


class RMSNorm(nn.Module):
    def __init__(self, d_model: int, eps: float = 1e-5, device=None, dtype=None):
        super().__init__()
        self.eps = eps
        self.weight = nn.Parameter(torch.empty(d_model, device=device, dtype=dtype))
        torch.nn.init.trunc_normal_(self.weight, mean=1, std=1, a=1, b=1)

    # (batch, seq_len, d_model)
    def forward(self, x: torch.Tensor) -> torch.Tensor:
        in_dtype = x.dtype
        new_x = x.to(torch.float32, False, True) 

        # RMS
        squared = torch.square(new_x)
        mean =  reduce(squared, "batch seq_len d_model -> batch seq_len 1", 'mean')  #torch.mean(squared, )
        root = torch.sqrt(mean + self.eps)
        new_x = einsum(new_x / root, self.weight, "... d_model, d_model -> ... d_model")
        
        return new_x.to(in_dtype)
        
        
        
        
        
        
        
        
        
        
        
        
        
