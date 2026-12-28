from collections import Counter
import os
import heapq
import regex as re
from itertools import pairwise
from typing import BinaryIO


def find_chunk_boundaries(
    file: BinaryIO,
    desired_num_chunks: int,
    split_special_token: bytes,
) -> list[int]:    
    """
    举个例子
    假设文件大小 103字节, desired_num_chunks = 4
    那么理论上每个chunk 分成 103 // 4 = 25 个字节,所以初始边界: [0, 25, 50, 75, 103]
    假设文章真正的分割符在 33, 52,86 的位置, 所以我们要把边界调整为[0, 33, 52, 86, 103]
    这个函数完成的就是这件事情
    """
    
    assert isinstance(split_special_token, bytes), "Must represent special token as a bytestring"
    

    # 计算文件有多少字节
    file.seek(0, os.SEEK_END)
    file_size = file.tell()
    file.seek(0)

    # 计算每个chunk分到多少字节（向下取整）
    chunk_size = file_size // desired_num_chunks

    chunk_boundaries = [i * chunk_size for i in range(desired_num_chunks + 1)]
    # 最后一个chunk的边界就是文件大小
    chunk_boundaries[-1] = file_size

    mini_chunk_size = 4096 

    for bi in range(1, len(chunk_boundaries) - 1):
        initial_position = chunk_boundaries[bi]
        file.seek(initial_position)  
        while True:
            # 先读一小块
            mini_chunk = file.read(mini_chunk_size)  

            # 如果读出来是空的，那就说明已经是文件尾了
            if mini_chunk == b"":
                chunk_boundaries[bi] = file_size
                break

            # 找特殊token，这里我们指的是结束token
            found_at = mini_chunk.find(split_special_token)
            if found_at != -1:
                # 如果找到了，说明这个chunk的边界要移动到这个特殊token后面
                chunk_boundaries[bi] = initial_position + found_at
                break
            initial_position += mini_chunk_size

    return sorted(set(chunk_boundaries))

def bpe_merge(pair_counts:Counter,pretoken_counts:Counter):
    max_pair = max(
        pair_counts,
        key = lambda pair: (pair_counts[pair],pair)
    )
    
    merged_pretoken_counts = Counter()
    # 元组不可变，先变为列表
    for tokens,freq in pretoken_counts.items():
        token_list = list(tokens)
        i = 0
        merged_tokens = list()
        while i < len(token_list):
            tmp = token_list[i:i+len(max_pair)]
            # 合并
            if (tmp == list(max_pair)):
                merge_str = bytes()
                for ch in tmp:
                    merge_str += ch
                merged_tokens.append(merge_str)
                i += len(max_pair)
            else:
                merged_tokens.append(token_list[i])
                i += 1
        merged_pretoken_counts[tuple(merged_tokens)] = freq                
    
    return (merged_pretoken_counts,max_pair)

def train_bpe(
    input_path: str | os.PathLike,
    vocab_size: int,
    special_tokens: list[str],
):
    with open(input_path, "rb") as f:
        num_processes = 4
        boundaries = find_chunk_boundaries(f, num_processes, b"<|endoftext|>")
        
        # 词表
        vocab_dict = dict()
        for i in range(256):
            vocab_dict[i] = bytes([i])
            
        # 合并记录
        merges = []
        
        # 词表添加特殊token
        for token in special_tokens:
            vocab_dict[len(vocab_dict)] = token.encode()
        
        # 给每个特殊token先转义，防止和split中的正则冲突
        special_tokens_escaped = []
        for token in special_tokens:
            special_tokens_escaped.append(re.escape(token))
        
        # 先转义, 再拼接
        pattern = "|".join(special_tokens_escaped)
        
        
        # gpt2 的正则串，这谁看得懂?
        PAT =  r"""'(?:[sdmt]|ll|ve|re)| ?\p{L}+| ?\p{N}+| ?[^\s\p{L}\p{N}]+|\s+(?!\S)|\s+"""
        pretoken_counts = Counter()
        # 这部分可以多进程并发，也就是一个进程一个chunk
        for start, end in zip(boundaries[:-1], boundaries[1:]):
            f.seek(start)
            chunk = f.read(end - start).decode("utf-8", errors="ignore")
            # 先根据特殊token来分
            chunk_params = re.split(pattern,chunk)
            for params in chunk_params:
                for i in re.finditer(PAT,params,concurrent=True):
                    pretoken_bytes = i.group().encode()
                    count_key = tuple(bytes([ch]) for ch in pretoken_bytes)
                    pretoken_counts[count_key] += 1
        
        while len(vocab_dict) < vocab_size:
            pair_counts = Counter()
            for ch,freq in pretoken_counts.items():
                for a,b in pairwise(ch):
                    pair_counts[(a,b)] += freq 
            (pretoken_counts,max_pair) = bpe_merge(pair_counts,pretoken_counts)
            merges.append(max_pair)
            new_byte_token = bytes()
            for bt in max_pair:
                new_byte_token += bt
            vocab_dict[len(vocab_dict)] = new_byte_token
    return (vocab_dict,merges)
