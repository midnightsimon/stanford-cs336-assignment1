import torch
from collections.abc import Iterable
import math

def gradient_clipping(parameters: Iterable[torch.nn.Parameter], max_l2_norm: float):
    eps = 10 ** -6
    
    squared_sum = 0
    for p in parameters:
        if p.grad is None:
            continue
        squares = p.grad ** 2
        squared_sum += torch.sum(squares).item()
    l2_norm = math.sqrt(squared_sum)
    
    if l2_norm < max_l2_norm:
        return
    
    for p in parameters:
        if p.grad is None: 
            continue
        p.grad = p.grad * (max_l2_norm / (l2_norm + eps))
    
    return