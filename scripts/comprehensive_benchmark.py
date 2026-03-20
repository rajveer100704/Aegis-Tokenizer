import time
import os
import csv
import psutil
import statistics
import tiktoken
from transformers import GPT2TokenizerFast
from python_wrapper import BPETokenizer

# Configuration
DATA_PATH = "data/wikitext_10k.txt"
WARMUP_RUNS = 2
BENCHMARK_RUNS = 5
BATCH_SIZE = 1000
NUM_THREADS = os.cpu_count() or 4

def get_memory_usage():
    process = psutil.Process(os.getpid())
    return process.memory_info().rss / (1024 * 1024)  # MB

def run_benchmark(name, tokenizer_fn, docs):
    print(f"Benchmarking {name}...")
    
    # Warmup
    for _ in range(WARMUP_RUNS):
        _ = tokenizer_fn(docs)
    
    latencies = []
    tokens_counts = []
    mem_start = get_memory_usage()
    
    start_time = time.perf_counter()
    for _ in range(BENCHMARK_RUNS):
        batch_start = time.perf_counter()
        results = tokenizer_fn(docs)
        latencies.append((time.perf_counter() - batch_start) / len(docs))
        tokens_counts.append(sum(len(ids) for ids in results))
    end_time = time.perf_counter()
    mem_end = get_memory_usage()
    
    total_time = end_time - start_time
    total_tokens = sum(tokens_counts)
    
    return {
        "Tokenizer": name,
        "Throughput (tok/sec)": f"{total_tokens / total_time:,.0f}",
        "Avg Latency (ms/doc)": f"{statistics.mean(latencies) * 1000:.4f}",
        "Peak Memory (MB)": f"{mem_end - mem_start:.2f}",
        "Total Tokens": total_tokens
    }

def main():
    if not os.path.exists(DATA_PATH):
        print(f"Error: {DATA_PATH} not found.")
        return

    with open(DATA_PATH, "r", encoding="utf-8") as f:
        docs = [line.strip() for line in f if line.strip()][:BATCH_SIZE]
    
    print(f"Loaded {len(docs)} documents for benchmarking.\n")
    
    # Initialize Tokenizers
    # 1. ParallelBPE (Ours)
    tokenizer = BPETokenizer()
    # Assume we use a pre-trained model or train a small one for bench
    if not os.path.exists("models/hf_compat_model"):
        tokenizer.train(DATA_PATH, vocab_size=5000, save_to="models/hf_compat_model")
    else:
        tokenizer.load("models/hf_compat_model")
        
    # 2. tiktoken
    tik_enc = tiktoken.get_encoding("gpt2")
    
    # 3. HuggingFace
    hf_tokenizer = GPT2TokenizerFast.from_pretrained("gpt2")

    benchmarks = [
        run_benchmark("ParallelBPE (Ours)", lambda d: tokenizer.batch_encode(d, NUM_THREADS), docs),
        run_benchmark("tiktoken (OpenAI)", lambda d: tik_enc.encode_ordinary_batch(d, num_threads=NUM_THREADS), docs),
        run_benchmark("GPT2TokenizerFast (HF)", lambda d: hf_tokenizer(d, add_special_tokens=False)["input_ids"], docs)
    ]

    # Display Results
    header = benchmarks[0].keys()
    print("\n" + "="*80)
    print(f"{'Tokenizer':<20} | {'Throughput':<15} | {'Latency':<15} | {'Memory (MB)':<12}")
    print("-" * 80)
    for res in benchmarks:
        print(f"{res['Tokenizer']:<20} | {res['Throughput (tok/sec)']:<15} | {res['Avg Latency (ms/doc)']:<15} | {res['Peak Memory (MB)']:<12}")
    print("="*80)

    # Export to CSV
    csv_file = "benchmark_results.csv"
    with open(csv_file, "w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=header)
        writer.writeheader()
        writer.writerows(benchmarks)
    print(f"\nResults exported to {csv_file}")

if __name__ == "__main__":
    main()
