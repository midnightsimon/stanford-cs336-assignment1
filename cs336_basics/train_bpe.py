from collections import Counter, defaultdict
from itertools import pairwise
import multiprocessing
import pretokenization_example
import pprint
import regex as re
import time
import resource
import sys
import pickle
'''

notes:  I just got the dang counter to look like it is counting.  Still ahve a lot of stuff to do

'''

def merge_stuff(bytestring_tuple: tuple[bytes, ...], b1: bytes, b2: bytes) -> tuple[bytes, ...]:
    ret: list[bytes] = []
    for i, bs in enumerate(bytestring_tuple):
        if(bs == b2 and ret and ret[-1] == b1):
            ret.pop()
            ret.append(b1 + b2)
        else:
            ret.append(bs)
    return tuple(ret)

def find_most_freq(counter) -> tuple[bytes, bytes]:
    mx: int = 0
    best_bytes = None
    for my_bytes, count in counter.items():
        if count > mx:
            mx = count
            best_bytes = my_bytes
        if count == mx:
            best_bytes = max(best_bytes, my_bytes)
    merged_bytes: tuple[bytes, bytes] = (best_bytes[0], best_bytes[1])
    return merged_bytes
         
def do_work(args) -> Counter:
    input_path, start, end = args
    print(input_path, start, end)
    ret = Counter()
    PAT = r"""'(?:[sdmt]|ll|ve|re)| ?\p{L}+| ?\p{N}+| ?[^\s\p{L}\p{N}]+|\s+(?!\S)|\s+"""
    with open(input_path, 'rb') as f:
        f.seek(start)
        s_data = f.read(end - start).decode("utf-8", errors="ignore")
        # Run pre-tokenization on your chunk and store the counts for each pre-token
        splits = s_data.split('<|endoftext|>')

        for split in splits:
            for token in re.finditer(PAT, split):
                cur_bytes_tuple = tuple(bytes([b]) for b in token.group().encode('utf-8'))
                ret[cur_bytes_tuple] += 1
    return ret

def pretokenize(input_path: str) -> dict[tuple[bytes,...], int]:
    pretoken_counter = Counter() 
    with open(input_path, 'rb') as f:
        num_processes = 20
        print('finding the chunks')
        boundaries = pretokenization_example.find_chunk_boundaries(f, num_processes, b"<|endoftext|>")
        print('got the chunks')
        zipped = [(input_path, s, e) for s, e in zip(boundaries[:-1], boundaries[1:])]
        
        with multiprocessing.Pool(processes=20) as pool:
            for res in pool.imap(do_work, zipped):
                print ("done?")
                pretoken_counter.update(res)
    print("returning the pretoken counter!!!!!!!!!!!")
    return pretoken_counter

def train_bpe(
    input_path: str, vocab_size: int, special_tokens: list[str]
) -> tuple[dict[int, bytes], list[tuple[bytes, bytes]]]:

    vocab: dict[int, bytes] = {}
    merges: list[tuple[bytes, bytes]] = []

    for x in range(256):
        vocab[len(vocab)] = bytes([x])

    for spec in special_tokens:
        vocab[len(vocab)] = spec.encode('utf-8')

    pretoken_counter = pretokenize(input_path)
    step = 0
    while(len(vocab) < vocab_size):
        counter = defaultdict(int)
        for token_bytes_tuple, count in pretoken_counter.items():    
            for a, b in pairwise(token_bytes_tuple):
                counter[(a, b)] += count
                        
        merged_bytes = find_most_freq(counter)
        print('merging', merged_bytes)
        merges.append(merged_bytes)
        # make new vocab if we can
        vocab[len(vocab)] = merged_bytes[0] + merged_bytes[1]
        for cur_bytes_tuple, count in list(pretoken_counter.items()):
            new_key = merge_stuff(cur_bytes_tuple, merged_bytes[0], merged_bytes[1])
            pretoken_counter.pop(cur_bytes_tuple)
            pretoken_counter[new_key] += count
        step += 1
            
    return vocab, merges
    
    
    
    
    

if __name__ == "__main__":
    # tracemalloc.start()
    start_time = time.perf_counter()
    
    # Problem 1, Assignment 1
    # vocab, merges = train_bpe("../data/TinyStoriesV2-GPT4-train.txt", 10000, ["<|endoftext|>"])
    
    # Problem 3, Assignment 1
    vocab, merges = train_bpe("../data/owt_valid.txt", 32000, ["<|endoftext|>"])
    
    end_time = time.perf_counter()
    elapsed_time = end_time - start_time
    print(f"Execution time: {elapsed_time:.4f} seconds")
    
    peak_memory = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss
    peak_mb = peak_memory / 1024 / 1024
    print(f"Peak Memory: {peak_mb:.2f} MB")
    
    # 1. Serialize and save to disk
    with open("./owt_vocab_data.pkl", "wb") as file:
        pickle.dump(vocab, file)
    with open("./owt_merge_data.pkl", "wb") as file:
        pickle.dump(merges, file)


# test_string = b"hello world!"
# result = tuple(bytes([b]) for b in test_string)
# b1 = b"l"
# b2 = b"o"
# print(result)
# print(merge_stuff(result, b1, b2))
