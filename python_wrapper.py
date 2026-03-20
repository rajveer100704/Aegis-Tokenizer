import os
import aegis_tokenizer
from typing import List, Optional, Union

class BPETokenizer:
    """
    A high-performance Pythonic wrapper for the C++ Aegis-Tokenizer.
    Provides a unified API for training and inference in ML pipelines.
    """
    
    def __init__(self, model_path: Optional[str] = None):
        """
        Initialize the tokenizer.
        :param model_path: Optional path to a directory containing vocab.json and merges.txt
        """
        self._tokenizer = parallel_bpe.BpeTokenizer()
        self._trainer = parallel_bpe.BpeTrainer()
        
        if model_path:
            self.load(model_path)

    def train(self, input_file: str, vocab_size: int, save_to: Optional[str] = None):
        """
        Train a new BPE model on a text file.
        :param input_file: Path to the training text corpus.
        :param vocab_size: Target vocabulary size.
        :param save_to: Optional directory to save the trained model artifacts.
        """
        if not os.path.exists(input_file):
            raise FileNotFoundError(f"Training file not found: {input_file}")
            
        print(f"Training BPE model on {input_file} (vocab_size={vocab_size})...")
        self._trainer.train(input_file, vocab_size)
        
        if save_to:
            self._trainer.save(save_to)
            self.load(save_to)

    def load(self, model_dir: str):
        """
        Load an existing BPE model from a directory.
        :param model_dir: Directory containing vocab.json and merges.txt
        """
        vocab_path = os.path.join(model_dir, "vocab.json")
        merges_path = os.path.join(model_dir, "merges.txt")
        
        if not os.path.exists(vocab_path) or not os.path.exists(merges_path):
            raise FileNotFoundError(f"Model artifacts not found in {model_dir}")
            
        self._tokenizer.load_vocab(vocab_path)
        self._tokenizer.load_merges(merges_path)

    def encode(self, text: str) -> List[int]:
        """
        Encode text into BPE token IDs.
        """
        if not text:
            return []
        return self._tokenizer.encode(text)

    def decode(self, tokens: List[int]) -> str:
        """
        Decode BPE token IDs back into text.
        """
        if not tokens:
            return ""
        return self._tokenizer.decode(tokens)

    def batch_encode(self, texts: List[str], num_threads: Optional[int] = None, use_multiprocessing: bool = False) -> List[List[int]]:
        """
        Perform high-performance batch encoding.
        :param texts: List of strings to encode.
        :param num_threads: Number of worker threads/processes.
        :param use_multiprocessing: If True, uses Python's multiprocessing (useful for massive datasets or heavy pre-processing).
        """
        if not texts:
            return []
        
        workers = num_threads or os.cpu_count() or 1
        
        if use_multiprocessing:
            from multiprocessing import Pool
            # Note: In a real production system, moving the tokenizer into 
            # shared memory or a worker-init would be more efficient.
            with Pool(processes=workers) as pool:
                return pool.map(self.encode, texts)
        
        return self._tokenizer.encode_batch(texts, workers)

    @property
    def cache_stats(self):
        """Returns internal LRU cache hit/miss statistics."""
        return {
            "hits": self._tokenizer.get_cache_hits(),
            "misses": self._tokenizer.get_cache_misses()
        }

    @property
    def infrastructure_metrics(self):
        """Returns complex infrastructure metrics from the C++ atomic registry."""
        return parallel_bpe.get_infrastructure_metrics()

    def reset_stats(self):
        """Reset internal performance counters."""
        self._tokenizer.reset_cache_stats()
