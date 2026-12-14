import os
import typing

import torch


def save_checkpoint(
    model: torch.nn.Module,
    optimizer: torch.optim.Optimizer,
    iteration: int,
    out: str | os.PathLike | typing.BinaryIO | typing.IO[bytes],
):
    my_dict = {
        'model_state': model.state_dict(), 
        'optim_state': optimizer.state_dict(),
        'iteration': iteration
    }    
    torch.save(my_dict, out)
    return

def load_checkpoint(
    src: str | os.PathLike | typing.BinaryIO | typing.IO[bytes],
    model: torch.nn.Module,
    optimizer: torch.optim.Optimizer,
):
    my_dict = torch.load(src)
    
    model.load_state_dict(my_dict['model_state'])
    optimizer.load_state_dict(my_dict['optim_state'])
    return my_dict['iteration']
