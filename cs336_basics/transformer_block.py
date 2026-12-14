import torch
import torch.nn as nn
from cs336_basics.rmsnorm import RMSNorm
from cs336_basics.rope import RoPE
from cs336_basics.swiglu import SwiGLU
from cs336_basics.multihead_self_attention import MultiHeadSelfAttention


class TransformerBlock(nn.Module):
    def __init__(self, d_model: int, num_heads: int, d_ff: int, max_seq_len: int, theta: float, device=None, dtype=None):
        super().__init__()

        d_head = d_model // num_heads
        rope = RoPE(theta, d_head, max_seq_len, device)
        self.attn = MultiHeadSelfAttention(d_model, num_heads, rope, device, dtype)
        self.ln1 = RMSNorm(d_model, 0.00001, device, dtype)
        self.ln2 = RMSNorm(d_model, 0.00001, device, dtype)
        self.ffn = SwiGLU(d_model, d_ff, device, dtype)
        
        
        
        
        

    def forward(self, x: torch.Tensor) -> torch.Tensor:
    
        y = x + self.attn(self.ln1(x))
        
        return y + self.ffn(self.ln2(y))
        # 𝑦 = 𝑥 + MultiHeadSelfAttention(RMSNorm(𝑥))
