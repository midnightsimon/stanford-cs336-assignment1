import torch
import torch.nn as nn

from cs336_basics.embedded import Embedded
from cs336_basics.transformer_block import TransformerBlock
from cs336_basics.rmsnorm import RMSNorm
from cs336_basics.softmax import softmax
from cs336_basics.linear import Linear

class TransformerLM(nn.Module):
    def __init__(
        self,
        vocab_size: int,
        context_length: int,
        num_layers: int,
        d_model: int,
        num_heads: int,
        d_ff: int,
        theta: float,
        device=None,
        dtype=None,
    ):
        super().__init__()
        self.token_embeddings = Embedded(vocab_size, d_model, device, dtype)
        transformer_blocks = []
        for i in range(num_layers):
            cur_block = TransformerBlock(d_model, num_heads, d_ff, context_length, theta, device, dtype)
            transformer_blocks.append(cur_block)
        
        self.ln_final = RMSNorm(d_model, 0.00001, device, dtype)
        self.layers = nn.ModuleList(transformer_blocks)
        self.lm_head = Linear(d_model, vocab_size, device, dtype)
        
            
        
    # (batch, seq_len)
    def forward(self, x: torch.Tensor) -> torch.Tensor:
        '''
         raw input is tokenized inputs (like the tinystory data set or open web text data as tokens)
         (batch, seq_len)
         ↓
         embedding function.  -> 50,257 * 1,600 = 80,411,200
         ↓
         (batch, seq_len, d_model)
         ↓
         transformer_block {n layers} ->
                MHA = 4 * d_model * d_model = 10,240,000
                SwiGLU = 3 * d_model * d_ff =  3 * 4,288 * 1600 = 20,582,400
                RMSNorm = d_model = 1600 = 1600 * 2 = 3200
                
                total per layer = 30,824,000
                total overall = 1,479,552,000
         ↓
         (batch, seq_len, d_model)     
         ↓
         ln_final -> d_model = 1600
         ↓
         (batch, seq_len, d_model) 
         ↓  
         lm_head. -> d_model * vocab_size  = 80,411,200
         ↓  
         (batch, seq_len, vocab_size)
         
         
         TOTAL TRAINABLE PARAMS for the assignment 1 thing is: 1,640,376,000
        '''
        res = self.token_embeddings(x)
        
        
        for block in self.layers:
            res = block(res)
        
        res = self.ln_final(res)
        
        return self.lm_head(res)
