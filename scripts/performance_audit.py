import time
import os
import psutil
import statistics
import json
from python_wrapper import BPETokenizer

# --- Baseline Pure Python BPE (Simplified for comparison) ---
class PurePythonBPE:
    def __init__(self, vocab_path, merges_path):
        with open(vocab_path, "r", encoding="utf-8") as f:
            self.vocab = json.load(f)
        with open(merges_path, "r", encoding="utf-8") as f:
            lines = f.readlines()[1:] # skip version
            self.merges = [tuple(line.strip().split()) for line in lines]
            self.bpe_ranks = dict(zip(self.merges, range(len(self.merges))))

    def encode(self, text):
        # Extremely simplified BPE encoding as a baseline
        tokens = list(text.encode("utf-8")) # Simplified byte-level
        tokens = [str(t) for t in tokens]
        
        while True:
            pairs = list(zip(tokens, tokens[1:]))
            if not pairs: break
            
            bigram = min(pairs, key=lambda p: self.bpe_ranks.get(p, float('inf')))
            if bigram not in self.bpe_ranks: break
            
            new_tokens = []
            i = 0
            while i < len(tokens):
                if i < len(tokens) - 1 and (tokens[i], tokens[i+1]) == bigram:
                    new_tokens.append(bigram[0] + bigram[1])
                    i += 2
                else:
                    new_tokens.append(tokens[i])
                    i += 1
            tokens = new_tokens
        return [self.vocab.get(t, 0) for t in tokens]

# --- Benchmark Suite ---
def benchmark_engine(name, tokenizer_fn, docs):
    print(f"Running {name}...")
    start_time = time.perf_counter()
    p = psutil.Process(os.getpid())
    cpu_measurements = []
    
    # Warmup
    _ = tokenizer_fn(docs[:10])
    
    for _ in range(3): # Averaging 3 runs
        cpu_measurements.append(p.cpu_percent(interval=0.1))
        results = tokenizer_fn(docs)
    
    end_time = time.perf_counter()
    return {
        "name": name,
        "time": end_time - start_time,
        "latency": (end_time - start_time) / len(docs),
        "cpu": statistics.mean(cpu_measurements),
        "tokens": sum(len(r) for r in results)
    }

def main():
    model_dir = "models/hf_compat_model"
    data_file = "data/wikitext_10k.txt"
    
    if not os.path.exists(model_dir):
        print("Model not found. Please train one first.")
        return
        
    with open(data_file, "r", encoding="utf-8") as f:
        docs = [line.strip() for line in f if line.strip()][:500]

    # Baseline: Pure Python
    py_bpe = PurePythonBPE(os.path.join(model_dir, "vocab.json"), os.path.join(model_dir, "merges.txt"))
    py_res = benchmark_engine("Pure Python (Baseline)", lambda d: [py_bpe.encode(txt) for txt in d], docs)

    # Optimized: C++ via Pybind11
    cpp_bpe = BPETokenizer(model_dir)
    cpp_res = benchmark_engine("C++ Optimized (Parallel)", lambda d: cpp_bpe.batch_encode(d, num_threads=8), docs)

    # Comparison
    speedup = py_res['time'] / cpp_res['time']
    
    print("\n" + "="*50)
    print(f"{'Metric':<20} | {'Pure Python':<12} | {'C++ Optimized':<12}")
    print("-" * 50)
    print(f"{'Total Time (s)':<20} | {py_res['time']:<12.4f} | {cpp_res['time']:<12.4f}")
    print(f"{'Avg Latency (ms)':<20} | {py_res['latency']*1000:<12.4f} | {cpp_res['latency']*1000:<12.4f}")
    print(f"{'CPU Usage (%)':<20} | {py_res['cpu']:<12.1f} | {cpp_res['cpu']:<12.1f}")
    print("-" * 50)
    print(f"SPEEDUP FACTOR: {speedup:.2f}x")
    print("=" * 50)
    
    print("\nHow to interpret results:")
    print("1. Total Time: Lower is better. C++ should be significantly faster due to the native implementation and parallel execution.")
    print("2. Latency: Time taken per request. Useful for real-time serving expectations.")
    print("3. CPU Usage: Higher is expected for the C++ parallel version as it utilizes all cores, whereas the baseline Python loop is single-threaded.")
    print("4. Speedup Factor: Direct ratio of performance increase. (e.g. 10x means C++ is 10 times faster).")

if __name__ == "__main__":
    main()
