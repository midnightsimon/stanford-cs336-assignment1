from math import sqrt

import torch
import torch.nn as nn
from einops import einsum


class Embedded(nn.Module):
    '''
    num_embeddings: int Size of the vocabulary
    embedding_dim: int Dimension of the embedding vectors, i.e., 𝑑model
    '''
    def __init__(self, num_embeddings, embedding_dim, device=None, dtype=None):
        super().__init__()
        self.weight = nn.Parameter(torch.empty((num_embeddings, embedding_dim), device=device, dtype=dtype))

        sigma2 = 1
        a = -3
        b =  3
        torch.nn.init.trunc_normal_(self.weight, mean=0, std=sqrt(sigma2), a=a, b=b)

    def forward(self, token_ids: torch.Tensor) -> torch.Tensor:
        return self.weight[token_ids]
