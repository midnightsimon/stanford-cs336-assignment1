from math import sqrt

import torch
import torch.nn as nn
from .linear import Linear
from einops import einsum



class SwiGLU(nn.Module):
    def __init__(self, d_model, d_ff=None, device=None, dtype=None):
        super().__init__()
        self.d_model = d_model
        self.d_ff = 8 * d_model // 3
        if d_ff:
            self.d_ff = d_ff
            
        mod = self.d_ff % 64
        if mod != 0:
            self.d_ff += (64 - mod)
        
        self.w1 = Linear(self.d_model, self.d_ff, device, dtype)
        self.w2 = Linear(self.d_ff, self.d_model, device, dtype)
        self.w3 = Linear(self.d_model, self.d_ff, device, dtype)
                                

        # sigma2 = 2 / (in_features + out_features)
        # a = sqrt(sigma2) * -3
        # b = sqrt(sigma2) * 3
        # torch.nn.init.trunc_normal_(self.weight, mean=0, std=sqrt(sigma2), a=a, b=b)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        
        # 𝑊 2(SiLU(𝑊 1𝑥) ⊙ 𝑊 3𝑥)
        before_SiLU = self.w1(x)
        after_SiLU = before_SiLU * torch.sigmoid(before_SiLU)
        
        w3x = self.w3(x)
        
        SiLUw1_w3 = w3x * after_SiLU
        final = self.w2(SiLUw1_w3)
        
        return final
        
        
        
        
        
        # return einsum(x, self.weight, "... d_in, d_out d_in -> ... d_out")
