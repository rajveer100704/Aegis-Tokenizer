import parallel_bpe
import time

def main():
    # Initialize tokenizer
    tokenizer = parallel_bpe.BpeTokenizer()
    
    print("Loading assets...")
    tokenizer.load_vocab("data/vocab.json")
    tokenizer.load_merges("data/merges.txt")
    
    # Test single encode/decode
    text = "Hello, world! This is a FAANG-grade BPE tokenizer."
    ids = tokenizer.encode(text)
    decoded = tokenizer.decode(ids)
    
    print(f"\nOriginal: {text}")
    print(f"Encoded IDS: {ids}")
    print(f"Decoded: {decoded}")
    
    # Test batch encode
    batch_texts = [
        "The quick brown fox jumps over the lazy dog.",
        "Artificial intelligence is transforming the world.",
        "Parallel processing improves throughput significantly."
    ] * 100
    
    print(f"\nBatch encoding {len(batch_texts)} strings...")
    start = time.time()
    batch_ids = tokenizer.encode_batch(batch_texts, num_threads=8)
    end = time.time()
    
    print(f"Batch encoding took: {end - start:.4f}s")
    print(f"Cache hits: {tokenizer.get_cache_hits()}")
    print(f"Cache misses: {tokenizer.get_cache_misses()}")

if __name__ == "__main__":
    main()
