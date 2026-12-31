from collections.abc import Iterable
from cs336_basics import bpe_train
import regex as re
import pickle
from itertools import pairwise

class BPETokenizer:
    def __init__(
        self,
        vocab: dict[int,bytes],
        merges: list[tuple[bytes,bytes]],
        special_tokens: list[str] | None = None
    ):
        self.vocab = vocab
        self.merges = merges
        self.reverse_vocab = {v: k for k,v in vocab.items()}
        self.origin_special_tokens = special_tokens
        # 建立一个缓存，这样之前encode了的word就不需要再encode一次了
        self.word_idlist_map = dict()
        # 建立一个反向map，这样就可以通过pair快速找出下标，而非全部遍历
        self.reverse_merges = dict()
        for i,pair in enumerate(merges):
            self.reverse_merges[pair] = i
        if special_tokens is not None:
            special_tokens.sort(reverse=True)
            # 像train一样，先转义
            special_tokens_escaped = []
            for token in special_tokens:
                token_escaped = re.escape(token)
                special_tokens_escaped.append(token_escaped)
            self.special_tokens = special_tokens_escaped
        else:
            self.special_tokens = None
    
    
    @classmethod
    def from_files(cls, vocab_filepath: str, merges_filepath: str, special_tokens: list[str] | None = None):
        with open(vocab_filepath,"rb") as f:
            vocab = pickle.load(f)
        with open(merges_filepath,"rb") as f:
            merges = pickle.load(f)
        return cls(vocab,merges,special_tokens)
    
    def encode(self, text: str):
        params = [text]
        ret_list = []
        if self.special_tokens:
            special_tokens_pattern = "|".join(self.special_tokens)
            # 添加括号，代表捕获
            special_tokens_pattern = "(" + special_tokens_pattern + ")"
            params = re.split(special_tokens_pattern,text)  
        for param in params:
            if self.origin_special_tokens and param in self.origin_special_tokens:
                # 特殊token直接转换
                ret_list.append(self.reverse_vocab[param.encode()])
                continue
            for word in re.finditer(bpe_train.GPT2_PAT,param,concurrent=None):
                word_bytes = word.group().encode()
                # 前面已经编码过了，直接用就好
                if word_bytes in self.word_idlist_map:
                    ret_list.extend(self.word_idlist_map[word_bytes])
                    continue
                current_id_list = []
                word_bytes_list = list(bytes([ch]) for ch in word_bytes)
                while True:
                    pair_bytes_list = []
                    for pair in pairwise(word_bytes_list):
                        pair_bytes_list.append(pair)
                    merged_bytes = self.merge_token(word_bytes_list,pair_bytes_list)
                    if merged_bytes is None:
                        break
                    word_bytes_list = merged_bytes
                for byte in word_bytes_list:
                    byte_id = self.reverse_vocab[byte]
                    ret_list.append(byte_id)
                    current_id_list.append(byte_id)
                self.word_idlist_map[word_bytes] = current_id_list 
        return ret_list
                        
                    
    def encode_iterable(self, iterable: Iterable[str]):
        for text in iterable:
            for id in self.encode(text):
                yield id
        
    def decode(self,ids: list[int]):
        byte_list = []
        for id in ids:
            byte = self.vocab[id]
            byte_list.append(byte)
        return b"".join(byte_list).decode(errors="replace")
            
    
    def merge_token(self,word_bytes: list[bytes],pair_bytes_list: list[tuple]):
        merges_idx = []
        merged_bytes = []
        for pair in pair_bytes_list:
            if pair in self.reverse_merges:
                merges_idx.append(self.reverse_merges[pair])
        if len(merges_idx) == 0:
            return None
        merges_idx.sort()
        pair = self.merges[merges_idx[0]]
        i = 0
        while i < len(word_bytes):
            tmp_pair = word_bytes[i:i+len(pair)]
            if tmp_pair == list(pair):
                merge_str = bytes()
                for j in pair:
                    merge_str += j
                merged_bytes.append(merge_str)
                i += len(pair)
            else:
                merged_bytes.append(word_bytes[i])
                i += 1
        # 匹配到一次，就要返回重新来了
        return merged_bytes
                
    