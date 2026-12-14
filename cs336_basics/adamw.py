from math import sqrt
from typing import Optional

import torch
import torch.nn as nn
from collections.abc import Callable, Iterable
from jaxtyping import Float, Int

class AdamW(torch.optim.Optimizer):
    
    def __init__(self, params, lr=1e-3, betas=(0.9,0.999), eps=1e-8, weight_decay=0.01):
        super().__init__(params, defaults={"lr": lr, "betas": betas, "eps": eps, "weight_decay": weight_decay})
        for group in self.param_groups:
            for p in group['params']:
                cur_m = torch.zeros_like(p)
                cur_v = torch.zeros_like(p)
                self.state[p]['m'] = cur_m
                self.state[p]['v'] = cur_v
                self.state[p]['t'] = 1

    def step(self, closure: Optional[Callable] = None) -> Float:
        loss = None if closure is None else closure()
        
        for group in self.param_groups:
            for p in group['params']:
                if p.grad is None:
                    continue
                denom = 1 - (group['betas'][0] ** self.state[p]['t'])
                top = sqrt(1 - (group['betas'][1] ** self.state[p]['t']))
                cur_lr = group['lr'] * (top / denom)
                with torch.no_grad():
                    p -= group['lr']*group['weight_decay']*p
                
                # 𝛽1𝑚 + (1 − 𝛽1)𝑔 
                # moment
                self.state[p]['m'] = group['betas'][0]*self.state[p]['m'] + (1 - group['betas'][0])*p.grad   
                
                # 𝛽2𝑣 + (1 − 𝛽2)𝑔2 
                # second moment
                self.state[p]['v'] = group['betas'][1]*self.state[p]['v'] + (1 - group['betas'][1])*(p.grad**2) 
                
                with torch.no_grad():
                    p -= cur_lr*self.state[p]['m']/(torch.sqrt(self.state[p]['v']) +  group['eps'])
                self.state[p]['t'] += 1
                
        return loss
