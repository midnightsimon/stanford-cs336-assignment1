from math import sqrt

import torch
import torch.nn as nn
from torch import arange
from einops import rearrange
import einops

class RoPE(nn.Module):
    cos_buffer: torch.Tensor 
    sin_buffer: torch.Tensor
    
    def __init__(self, theta: float, d_k: int, max_seq_len: int, device=None):
        super().__init__()
        self.theta = theta
        
        
        ks = torch.arange(1, d_k // 2 + 1, device=device)
        tokens = torch.arange(max_seq_len, device=device)
                
        thetas = self.theta ** (((2*ks)-2) / d_k)
        thetas = 1 / thetas
        tokens_d = einops.einsum(tokens, thetas, 'seq_len, d_half -> seq_len d_half')

        self.cos = torch.cos(tokens_d[tokens])
        self.sin = torch.sin(tokens_d[tokens])
        
        self.register_buffer("cos_buffer", self.cos, persistent=False) 
        self.register_buffer("sin_buffer", self.sin, persistent=False) 

    '''
    Did the test pass? Some things to look at either way: 
    
    IT PASSED, BUT IMPLEMENTATION SUCKS

1. Range of the lookup table. You build tokens from arange(seq_len), where seq_len is the length of token_positions. Then you index the table with the values in token_positions. Is there any guarantee those values are less than seq_len? Say you get a sequence of 4 tokens at positions [10, 11, 12, 13]. What would tokens_d[token_positions] do? Which constructor argument tells you the largest position you need to support?

2. Where the table gets built. You rebuild this table on every forward call, but it depends only on theta, d_k and max_seq_len. All three are known in __init__. The handout suggests precomputing it once there. Read about register_buffer (and its persistent flag) in the nn.Module docs to see why a buffer suits this better than a plain attribute.

3. Device. torch.arange(...) creates tensors on the CPU by default. If x is on a GPU, what happens when you multiply them? __init__ takes a device argument for this reason.

4. Dtype in the einsum. tokens holds integers and thetas holds floats. Some PyTorch ops require both inputs to have the same dtype. If you get a dtype error on that line, that's why.

    
    '''
    
    #.          (..., seq_len, d_k)    (..., seq_len)
    def forward(self, x: torch.Tensor, token_positions: torch.Tensor) -> torch.Tensor:
        
        evens = x[...,::2]
        odds = x[...,1::2]
        even_cos = evens * self.cos_buffer[token_positions]
        even_sin = evens * self.sin_buffer[token_positions]
        odd_cos = odds * self.cos_buffer[token_positions]
        odd_sin = odds * self.sin_buffer[token_positions]        
        
        ret = torch.empty_like(x)
        
        ret[...,::2] = even_cos - odd_sin
        ret[...,1::2] = odd_cos + even_sin
        
        return ret


if __name__ == "__main__":
    
    test = arange(1, 25)
    # print(test)

    # (3, 8)
    test = rearrange(test, "(seq_len d_k) -> seq_len d_k", d_k=8)

    # print(test)

    #(3 4 2)
    y = rearrange(test, "... seq_len (rows cols) -> ... seq_len rows cols", rows=8//2)


    # # 3.    4.    2
    # #dim0, dim1, dim2
    # print(y.shape)
    # print(y)
    # print(y[0]) # [[1 2], [3 4], [5 6], [7 8]]
    # print(y[:, 0]) # the first element of the 2nd dimension in the tensor
    # print(y[0, 0]) # [1 2]
    # print('is this it?', y[:, :, 0]) # the first element of every 

    # print(y[:, 0, :])
    left_eggs = y[..., 0]
    right_eggs = y[..., 1]
    my_rope = RoPE(10, 8, 1000)
    pos = arange(0, 3)
    thetas = my_rope(test, pos)
    print('odds', left_eggs)
    print('evens', right_eggs)
    print(thetas)
    
    sins = torch.sin(thetas)
    coss = torch.cos(thetas)
    
        
        
        
        
    
