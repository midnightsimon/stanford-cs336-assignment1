


import os
import typing
import argparse
import numpy as np
import torch
from cs336_basics.checkpointing import load_checkpoint, save_checkpoint
from cs336_basics.adamw import AdamW
from cs336_basics.data_loading import data_loading
from cs336_basics.transformer_lm import TransformerLM
from cs336_basics.tokenizer import Tokenizer
from cs336_basics.cross_entropy import cross_entropy

def decode(text_promp, model, tokenizer):
    # we need to tokenize the text_promp using our vocab from whatever model (like tiny stories)
    pass

def main():
    p = argparse.ArgumentParser(description="Process data files")
    p.add_argument("--prompt", help="say something")
    p.add_argument("--num_iterations", help="how many iterations")
    p.add_argument("--tokenized_input", required=True, help="path to tokenized input")
    opts = p.parse_args()
      
    #build model
    vocab_size = 10000
    context_length = 256
    d_model = 512
    d_ff = 1344
    num_layers = 4
    num_heads = 16
    theta = 10000
    device = 'mps'
    dtype = None

    model = TransformerLM(vocab_size, context_length, num_layers, d_model, num_heads, d_ff, theta, device, dtype)

    tiny_stories_tokenizer: Tokenizer | None = Tokenizer({}, [])
    tiny_stories_tokenizer = tiny_stories_tokenizer.from_files('/Users/midnightsimon/Projects/assignment1-basics/cs336_basics/vocab_data.pkl', '/Users/midnightsimon/Projects/assignment1-basics/cs336_basics/merge_data.pkl')

    decode(opts.prompt, model, tiny_stories_tokenizer)
    pass
    

if __name__ == "__main__":
    main()
    pass