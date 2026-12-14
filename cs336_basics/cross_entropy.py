import torch

from cs336_basics.softmax import softmax
import einops

  # (batch_size ... vocab_size)
def cross_entropy(x: torch.Tensor, targets: torch.Tensor):

    mx = torch.amax(x, -1, True)
    shifted_x = x - mx
    exps = torch.exp(shifted_x)
    
    logsums = torch.log(torch.sum(exps, -1, True))
    
    targets = einops.rearrange(targets, '... -> ... 1')
    real_targets = shifted_x.gather(-1, targets)
    real_targets -= logsums
    
    return -real_targets.mean()
    
