import torch
from torch import Tensor
from jaxtyping import Float, Bool
from cs336_basics.softmax import softmax
from einops import einsum
import math

def scaled_dot_product_attention(Q: Float[Tensor, "batch ... q d_k"], 
                                 K: Float[Tensor, "batch ... keys d_k"], 
                                 V: Float[Tensor, "batch ... keys d_v"],
                                 mask: Bool[Tensor, "seq_len seq_len"] | None = None):
    
    qk = einsum(Q, K, 'batch ... q d_k, batch ... keys d_k -> batch ... q keys')
    d_k = Q.size(-1)
    
    if mask is not None:
        mask = mask == False
        qk = torch.masked_fill(qk, mask, -math.inf)

    
    sm = softmax(qk / (d_k) ** 0.5, -1)

    
    ans = einsum(sm, V, 'batch ... q keys, batch ... keys d_v -> batch ... q d_v')
    
    return ans
    