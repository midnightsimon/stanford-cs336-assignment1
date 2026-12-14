from collections import defaultdict
from collections.abc import Iterable, Iterator
import pickle
import regex as re
import sys
import numpy as np



def merge_stuff(byteseq: list[bytes], b1: bytes, b2: bytes) -> list[bytes]:
    ret: list[bytes] = []
    for i, bs in enumerate(byteseq):
        if(bs == b2 and ret and ret[-1] == b1):
            ret.pop()
            ret.append(b1 + b2)
        else:
            ret.append(bs)
    return ret


class Tokenizer:
    
    def __init__(self, vocab: dict[int, bytes], merges: list[tuple[bytes, bytes]], special_tokens=None):
        self.vocab_int_to_bytes = vocab
        self.vocab: dict[bytes, int] = {}
        self.merges: dict[tuple[bytes, bytes], int] = {}
        self.special_tokens: list[str] | None = None
        for token_id, token_bytes in vocab.items():
            self.vocab[token_bytes] = token_id

        for i, pair in enumerate(merges):
            self.merges[pair] = i
        self.special_tokens = special_tokens
        if(self.special_tokens):
            self.special_tokens.sort(key=lambda x: -len(x))
    
    @classmethod
    def from_files(cls, vocab_filepath, merges_filepath, special_tokens=None): 
        vocab: dict[int, bytes] = {}
        merges: list[tuple[bytes, bytes]] = []
        try:
            with open(vocab_filepath, "rb") as f:
               vocab = pickle.load(f)
        except Exception as e:  # noqa: BLE001 - report and move on to the next file
            print(f"  error: {e}\n")
            return
        try:
            with open(merges_filepath, "rb") as f:
               merges = pickle.load(f)
        except Exception as e:  # noqa: BLE001 - report and move on to the next file
            print(f"  error: {e}\n")
            return
        return Tokenizer(vocab, merges, special_tokens)

    def encode(self, text: str) -> list[int]:
        # 1) turn merges into hashmap (bytes, bytes) -> index
        # 2) iterate over pairs of bytesequence in each token and look up for best
        if len(self.vocab) == 0:
            return []
        
        my_cache = defaultdict(list[int])
        ret = []
        PAT = r"""'(?:[sdmt]|ll|ve|re)| ?\p{L}+| ?\p{N}+| ?[^\s\p{L}\p{N}]+|\s+(?!\S)|\s+"""
        
        
        # splits = text.split('<|endoftext|>')
        
        
        
        '''
        continue here tomorrow:
        
        special tokens define hard segmentation boundaries during training,
        but they should not themselves contribute to merge counts. This can be done using re.split with
        "|".join(special_tokens) as the delimiter (with careful use of re.escape since | may occur in the special
        tokens). The test test_train_bpe_special_tokens will test for this.
        '''
        
        splits = [text]
        if self.special_tokens:
            splits = re.split('(' + "|".join(map(re.escape, self.special_tokens)) + ')', text)
        
        for i, split in enumerate(splits):
            
            if self.special_tokens and split in self.special_tokens:
                ret.append(self.vocab[split.encode('utf-8')])
                continue
            for token in re.finditer(PAT, split):
                if token in my_cache:
                    ret.extend(my_cache[token])
                keep_going = True
                cur_bytes_list = [bytes([b]) for b in token.group().encode('utf-8')]
                while(keep_going):
                    best_pair = None
                    best_pair_idx = 1e12
                    for i in range(1, len(cur_bytes_list)):
                        cur_pair = (cur_bytes_list[i-1], cur_bytes_list[i])
                        if(cur_pair in self.merges and self.merges[cur_pair] < best_pair_idx):
                            best_pair = cur_pair
                            best_pair_idx = self.merges[cur_pair]
                    
                    if(best_pair):
                        after_merge_bytes = merge_stuff(cur_bytes_list, best_pair[0], best_pair[1])
                        cur_bytes_list = after_merge_bytes
                    else:
                        ret.extend([self.vocab[bseq] for bseq in cur_bytes_list])
                        keep_going = False
        return ret
         

    def encode_iterable(self, iterable: Iterable[str]) -> Iterator[int]:
        buffer: str = ''
        for chunk in iterable:
            buffer += chunk
            idx = buffer.find('<|endoftext|>')
            if(idx != -1):
                ret = self.encode(buffer[:idx])
                buffer = buffer[idx:]
                yield from ret
        
        if buffer:
            ret = self.encode(buffer)
            yield from ret
    
    def decode(self, ids: list[int]):
        ret: bytes = b''
        for token_id in ids:
            ret += self.vocab_int_to_bytes[token_id]
        return ret.decode('utf-8', errors='replace')

if __name__ == "__main__": 
    owt_tokenizer: Tokenizer | None = Tokenizer({}, [])
    owt_tokenizer = owt_tokenizer.from_files('/Users/midnightsimon/Projects/assignment1-basics/cs336_basics/owt_vocab_data.pkl', '/Users/midnightsimon/Projects/assignment1-basics/cs336_basics/owt_merge_data.pkl')

    tiny_stories_tokenizer: Tokenizer | None = Tokenizer({}, [])
    tiny_stories_tokenizer = tiny_stories_tokenizer.from_files('/Users/midnightsimon/Projects/assignment1-basics/cs336_basics/vocab_data.pkl', '/Users/midnightsimon/Projects/assignment1-basics/cs336_basics/merge_data.pkl')

    tiny_10_path = '/Users/midnightsimon/Projects/assignment1-basics/data/TinyStoriesV2-10Docs.txt'
    tiny_valid_path = '/Users/midnightsimon/Projects/assignment1-basics/data/TinyStoriesV2-GPT4-valid.txt'
    tiny_train_path = '/Users/midnightsimon/Projects/assignment1-basics/data/TinyStoriesV2-GPT4-train.txt'
    tiny_10_docs = ''
    with open(tiny_10_path, encoding="utf-8") as file:
        tiny_10_docs = file.read()
        
    owt_10_path = '/Users/midnightsimon/Projects/assignment1-basics/data/owt-10Docs.txt'
    owt_valid_path = '/Users/midnightsimon/Projects/assignment1-basics/data/owt_valid.txt'
    owt_train_path = '/Users/midnightsimon/Projects/assignment1-basics/data/owt_train.txt'
    owt_10_docs = ''
    with open(owt_10_path, encoding="utf-8") as file:
        owt_10_docs = file.read()
        
    
    def tokenize_and_write_to_file(input_path: str, output_path: str, toke: Tokenizer):
        with open(input_path, encoding="utf-8") as file:
            print('open path', input_path)
            with open(output_path, 'wb') as out_file:
                print('open out file?', out_file)
                arr = np.fromiter(toke.encode_iterable(file), dtype=np.uint16)
                print ('did some arr thing')
                arr.tofile(out_file)
                print('done')        
    prefix = '/Users/midnightsimon/Projects/assignment1-basics/data/'
    if owt_tokenizer and tiny_stories_tokenizer:
        tokenize_and_write_to_file(tiny_train_path, prefix + 'tiny_train_token_ids.bin', tiny_stories_tokenizer)
        tokenize_and_write_to_file(owt_valid_path, prefix + 'owt_valid_token_ids.bin', owt_tokenizer)
        tokenize_and_write_to_file(owt_train_path, prefix + 'owt_train_token_ids.bin', owt_tokenizer)
        


        # owt_encoded = tiny_stories_tokenizer.encode(owt_10_docs)
        # tiny_encoded = owt_tokenizer.encode(tiny_10_docs)
        
        # owt_bytes = len(owt_10_docs.encode('utf-8'))
        # owt_enc_bytes = len(owt_encoded)
        # tiny_bytes = len(tiny_10_docs.encode('utf-8'))
        # tiny_enc_bytes = len(tiny_encoded)
        
        # print('owt', owt_bytes, '/', owt_enc_bytes, owt_bytes / owt_enc_bytes)
        # print('tiny', tiny_bytes, '/', tiny_enc_bytes, tiny_bytes / tiny_enc_bytes )
        
        
        