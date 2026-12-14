


import numpy.typing as npt
import einops
import numpy as np
import torch

def data_loading(x: npt.NDArray, batch_size: int, context_length: int, device: str='mps') -> tuple[torch.Tensor, torch.Tensor]:
    
    # my_tensor = torch.tensor(x)
    n = len(x)
    
    rng = np.random.default_rng()

    ret_tokens = torch.empty((batch_size, context_length), device=device, dtype=torch.int32)
    ret_targets = torch.empty((batch_size, context_length), device=device, dtype=torch.int32)

    for pos in range(batch_size):
        i = rng.integers(0, (n - context_length))
          
        seq = x[i:i+context_length]
        targets = x[i+1:i+1+context_length]
        ret_tokens[pos]= torch.tensor(seq, device=device,dtype=torch.int32)
        ret_targets[pos] = torch.tensor(targets, device=device,dtype=torch.int32)

        
        
    return (ret_tokens, ret_targets)
    
    
    '''
        [x1 x2 x3 x4 x5 x6] =   length 6
        
        [
            [x1 x2 x3]
            [x4 x5 x6]
        ]
        
        b = 2
        context_len = 3
        
        return ((batch_size, context_length) , (batch_size, context_length))
        
        ([[x1, x2, x3], [x2, x3, x4])   batch0
        ([x2, x3, x4], [x3, x4, x5]).  batch1
        ([x3, x4, x5], [x4, x5, x6]).  batch1
    
    '''