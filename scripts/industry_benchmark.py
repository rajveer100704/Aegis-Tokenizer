import time
import csv
import parallel_bpe
import tiktoken
from transformers import GPT2TokenizerFast
from statistics import median
import os

DATA_PATH = "data/wikitext_10k.txt"
TRIALS = 3

def read_docs(path):
    if not os.path.exists(path):
        return ["This is a test document."] * 1000
    with open(path, "r", encoding="utf-8") as f:
        return [line.strip() for line in f if line.strip()]

def bench_parallel_bpe(docs, num_threads=8):
    tok = parallel_bpe.BpeTokenizer()
    tok.load_vocab("data/vocab.json")
    tok.load_merges("data/merges.txt")
    
    # Warmup
    _ = tok.encode_batch(docs, num_threads)
    
    times = []
    for _ in range(TRIALS):
        start = time.perf_counter()
        res = tok.encode_batch(docs, num_threads)
        times.append(time.perf_counter() - start)
    
    avg_tokens = sum(len(r) for r in res)
    return median(times), avg_tokens

def bench_tiktoken(docs, num_threads=8):
    enc = tiktoken.get_encoding("r50k_base")
    _ = enc.encode_ordinary_batch(docs, num_threads=num_threads)
    
    times = []
    for _ in range(TRIALS):
        start = time.perf_counter()
        res = enc.encode_ordinary_batch(docs, num_threads=num_threads)
        times.append(time.perf_counter() - start)
        
    avg_tokens = sum(len(r) for r in res)
    return median(times), avg_tokens

def bench_hf(docs):
    tok = GPT2TokenizerFast.from_pretrained("gpt2")
    _ = tok(docs, add_special_tokens=False)["input_ids"]
    
    times = []
    for _ in range(TRIALS):
        start = time.perf_counter()
        res = tok(docs, add_special_tokens=False)["input_ids"]
        times.append(time.perf_counter() - start)
    
    avg_tokens = sum(len(r) for r in res)
    return median(times), avg_tokens

def main():
    docs = read_docs(DATA_PATH)
    print(f"Loaded {len(docs)} documents.")
    
    print("\nRunning benchmarks (8 threads where applicable)...")
    
    try:
        t_pbpe, tok_pbpe = bench_parallel_bpe(docs)
        print(f"Parallel-BPE: {tok_pbpe/t_pbpe/1e6:.2f} M tokens/sec")
    except Exception as e:
        print(f"Parallel-BPE failed: {e} (Ensure library is built and in PYTHONPATH)")

    t_tik, tok_tik = bench_tiktoken(docs)
    print(f"tiktoken:     {tok_tik/t_tik/1e6:.2f} M tokens/sec")
    
    t_hf, tok_hf = bench_hf(docs)
    print(f"HF Fast:      {tok_hf/t_hf/1e6:.2f} M tokens/sec")

if __name__ == "__main__":
    main()
