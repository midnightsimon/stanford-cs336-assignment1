import os
import typing
import argparse
import numpy as np
import torch
from cs336_basics.checkpointing import load_checkpoint, save_checkpoint
from cs336_basics.adamw import AdamW
from cs336_basics.data_loading import data_loading
from cs336_basics.transformer_lm import TransformerLM
from cs336_basics.cross_entropy import cross_entropy

def trainer(opts):
    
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
    save_path = '/Users/midnightsimon/Projects/assignment1-basics/data/last_run'
    
    model = TransformerLM(vocab_size, context_length, num_layers, d_model, num_heads, d_ff, theta, device, dtype)
    print('model built')
    
    #build optimizer
    optimizer = AdamW(model.parameters())
    print('optimizer ready')
    # tokenized_input
    input_tokens = np.memmap(opts.tokenized_input, dtype=np.uint16,mode='r')
    print('input tokens loaded')
    #load opts.state_file
    prev_iteration_number = 0
    if opts.state_file:
        prev_iteration_number = load_checkpoint(opts.state_file, model, optimizer)
        print('previous state loaded: ', prev_iteration_number)
        
    batch_size = 32
    num_iterations = int(opts.num_iterations)
    print('running the training...')
    for i in range(prev_iteration_number, num_iterations):
        
        batch = data_loading(input_tokens, batch_size, context_length)
        predictions = model(batch[0])
        loss = cross_entropy(predictions,batch[1])
        if i % 100 == 0:
            print(i, "loss is: ", loss.cpu().item())
        if i > 0 and i % 1000 == 0:
            print('saving to ', save_path)
            save_checkpoint(model, optimizer, i, save_path)
        loss.backward()
        optimizer.step()
        # learning rate scheduler (idk how to use yet)
        
        optimizer.zero_grad()
    
    print('finished training, very nice.')
    print('saving to ', save_path)  
    save_checkpoint(model, optimizer, num_iterations, save_path)
        
def main():
    p = argparse.ArgumentParser(description="Process data files")
    p.add_argument("--state_file", help="path to load some previous state that we saved")
    p.add_argument("--num_iterations", help="how many iterations")
    p.add_argument("--tokenized_input", required=True, help="path to tokenized input")
    opts = p.parse_args()
    
    print(opts)
    trainer(opts)
    pass
    

if __name__ == "__main__":
    main()
    pass
# load tokenized input thing (big array of ints)

# get a batch from our data_loader thing

# optional (load state into model/optimizer)

# create an optimizer obj

# run that batch thru the model?

# save some model state 