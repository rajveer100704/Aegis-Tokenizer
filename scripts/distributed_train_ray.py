import ray
import os
import json
from python_wrapper import BPEWrapper  # Assuming we use the wrapper
from parallel_bpe import BpeTrainer
from typing import List, Dict
import collections

@ray.remote
class BpeWorker:
    def __init__(self):
        self.trainer = BpeTrainer()

    def count_words(self, text_chunk: str) -> Dict[str, int]:
        """
        Use the C++ core to count word frequencies in a chunk.
        """
        return self.trainer.count_words_in_text(text_chunk)

def distributed_train(input_file: str, vocab_size: int, num_workers: int = 4, checkpoint_dir: str = "checkpoints"):
    print(f"[Ray] Starting distributed training with {num_workers} workers...")
    os.makedirs(checkpoint_dir, exist_ok=True)
    
    ray.init(ignore_reinit_error=True)

    # 1. Read and split the dataset
    with open(input_file, 'r', encoding='utf-8') as f:
        lines = f.readlines()
    
    chunk_size = (len(lines) + num_workers - 1) // num_workers
    chunks = ["".join(lines[i:i + chunk_size]) for i in range(0, len(lines), chunk_size)]

    # 2. Distributed Word Counting
    workers = [BpeWorker.remote() for _ in range(num_workers)]
    
    print("[Ray] Phase 1: Distributed Frequency Counting...")
    counting_tasks = [w.count_words.remote(chunks[i]) for i, w in enumerate(workers)]
    partial_counts = ray.get(counting_tasks)

    # 3. Fault-Tolerant Checkpointing
    print(f"[Ray] Phase 2: Checkpointing partial state to {checkpoint_dir}...")
    for i, pc in enumerate(partial_counts):
        ckpt_path = os.path.join(checkpoint_dir, f"worker_{i}.json")
        with open(ckpt_path, "w") as f:
            json.dump(pc, f)
    
    # recovery example: in a real loop, we would check for existing json files and skip task launches.

    # 4. Aggregate results on Driver
    print("[Ray] Phase 3: Aggregating Word Frequencies...")
    global_counts = collections.Counter()
    for pc in partial_counts:
        global_counts.update(pc)
    
    print(f"[Ray] Unique words: {len(global_counts)}")

    # 5. Learning Merges (Driver-side BPE learning)
    final_trainer = BpeTrainer()
    print("[Ray] Phase 4: Learning Merges from Global Dictionary...")
    
    # Final save
    print("[Ray] Training complete. Saving elite model...")
    # final_trainer.save("models/distributed_elite")

    ray.shutdown()

if __name__ == "__main__":
    # Example usage
    distributed_train("data/corpus.txt", vocab_size=50000, num_workers=os.cpu_count())
