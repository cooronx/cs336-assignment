from collections import Counter,defaultdict
import os
import argparse
import time
import regex as re
import pickle
from itertools import pairwise
from typing import BinaryIO
from multiprocessing import Pool


# gpt2 的正则串，这谁看得懂?
GPT2_PAT =  r"""'(?:[sdmt]|ll|ve|re)| ?\p{L}+| ?\p{N}+| ?[^\s\p{L}\p{N}]+|\s+(?!\S)|\s+"""

def find_chunk_boundaries(
    file: BinaryIO,
    desired_num_chunks: int,
    split_special_token: bytes,
) -> list[int]:    
    """
    根据特殊token进行分割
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

def bpe_merge(max_pair:tuple,max_pair_idx: set,words: list):
    # 建立索引后，这里就只需要遍历pair所出现的pretoken就行了
    for idx in max_pair_idx:
        word = words[idx]
        i = 0
        merged_token = []
        while i < len(word):
            tmp = word[i:i+len(max_pair)]
            # 合并
            if (tmp == max_pair):
                merge_str = bytes()
                for ch in tmp:
                    merge_str += ch
                merged_token.append(merge_str)
                i += len(max_pair)
            else:
                merged_token.append(word[i])
                i += 1           
        words[idx] = tuple(merged_token)
    

def pretoken_cal(input_path: str,start: int,end: int,pattern: str):
    pretoken_counts = Counter()
    #每个进程独立读取文件
    process_file = open(input_path,"rb")
    process_file.seek(start)
    chunk = process_file.read(end - start).decode("utf-8", errors="ignore")
    # 先根据特殊token来分
    chunk_params = re.split(pattern,chunk)
    for params in chunk_params:
        for i in re.finditer(GPT2_PAT,params,concurrent=True):
            pretoken_bytes = i.group().encode()
            count_key = tuple(bytes([ch]) for ch in pretoken_bytes)
            pretoken_counts[count_key] += 1
    return pretoken_counts

def train_bpe(
    input_path: str | os.PathLike,
    vocab_size: int,
    special_tokens: list[str],
    is_serializable: bool = False
):
    with open(input_path, "rb") as f:
        num_processes = 8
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
        
        pretoken_counts = Counter()
        freq_count_start = time.perf_counter()
        # 这部分可以多进程并发，也就是一个进程一个chunk
        pool = Pool(processes=num_processes)
        task_params = []
        for start, end in zip(boundaries[:-1], boundaries[1:]):
            task_params.append((input_path,start,end,pattern))
        result = pool.starmap(pretoken_cal,task_params)
        for count_map in result:
            pretoken_counts.update(count_map)
            
        freq_count_end = time.perf_counter()
        print(f"统计频率总耗时: {freq_count_end - freq_count_start:.2f} 秒")

        words = list(pretoken_counts)
        freqs = list(pretoken_counts.values())
        pair_counts = Counter()
        pair_idx_map = defaultdict(set)
        for idx,word in enumerate(words):
            for a,b in pairwise(word):
                # 统计频率
                pair_counts[(a,b)] += freqs[idx]
                # 建立索引
                pair_idx_map[(a,b)].add(idx)
        while len(vocab_dict) < vocab_size:
            # 找到本次需要merge的pair
            max_pair = max(
                pair_counts,
                key = lambda pair: (pair_counts[pair],pair)
            )
            max_pair_idx = pair_idx_map[max_pair].copy()
            merges.append(max_pair)
            new_byte_token = bytes()
            for bt in max_pair:
                new_byte_token += bt
            vocab_dict[len(vocab_dict)] = new_byte_token
            # 先减去旧的
            for idx in max_pair_idx:
                word = words[idx]
                freq = freqs[idx]
                for a,b in pairwise(word):
                    pair_counts[(a,b)] -= freq
                    pair_idx_map[(a,b)].discard(idx)
            # 合并
            bpe_merge(max_pair,max_pair_idx,words)
            # 再更新新的
            for idx in max_pair_idx:
                word = words[idx]
                freq = freqs[idx]
                for a,b in pairwise(word):
                    pair_counts[(a,b)] += freq
                    pair_idx_map[(a,b)].add(idx)
    if is_serializable:
        with open("vocab.pkl","wb") as f:
            pickle.dump(vocab_dict,f)
        with open("merges.pkl","wb") as f:
            pickle.dump(merges,f)
        print("序列化保存成功")
    
    return (vocab_dict,merges)

def main():
    parser = argparse.ArgumentParser()

    parser.add_argument("--input_path", type=str, required=True)
    parser.add_argument("--serialize", action="store_true", help="是否序列化保存")
    parser.add_argument("--vocab_size", type=int, default=10000)
    parser.add_argument("--special_tokens", type=str, nargs="+", default=["<|endoftext|>"])

    args = parser.parse_args()
    
    start = time.perf_counter()
    
    train_bpe(args.input_path,args.vocab_size,args.special_tokens,args.serialize)

    end = time.perf_counter()
    print(f"训练总耗时: {end - start:.2f} 秒")

if __name__ == "__main__":
    main()
    
