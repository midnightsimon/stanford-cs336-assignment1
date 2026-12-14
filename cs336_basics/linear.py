from math import sqrt

import torch
import torch.nn as nn
from einops import einsum


class Linear(nn.Module):
    def __init__(self, in_features, out_features, device=None, dtype=None):
        super().__init__()
        self.weight = nn.Parameter(torch.empty((out_features, in_features), device=device, dtype=dtype))

        sigma2 = 2 / (in_features + out_features)
        a = sqrt(sigma2) * -3
        b = sqrt(sigma2) * 3
        torch.nn.init.trunc_normal_(self.weight, mean=0, std=sqrt(sigma2), a=a, b=b)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return einsum(x, self.weight, "... d_in, d_out d_in -> ... d_out")
