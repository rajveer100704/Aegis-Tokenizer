import parallel_bpe
import os

def main():
    # 1. Initialize the Trainer
    # Note: In our modular architecture, create_trainer() returns a unique_ptr to bpe::core::ITrainer
    # For this demonstration, we expose StreamingBpeTrainer specifically if needed, 
    # or use a registry.
    
    # Let's assume we've added StreamingBpeTrainer to our python bindings. 
    # (I'll update the bindings next).
    
    print("--- BPE Training Pipeline ---")
    trainer = parallel_bpe.BpeTrainer()
    
    input_data = "data/wikitext_10k.txt"
    output_dir = "models/custom_bpe"
    vocab_size = 1000  # Small vocab for demonstration
    
    if not os.path.exists(input_data):
        print(f"Error: {input_data} not found. Please run scripts/make_wikitext_10k.py first.")
        return

    print(f"Training on {input_data} with vocab_size={vocab_size}...")
    trainer.train(input_data, vocab_size)
    
    print(f"Saving model to {output_dir}...")
    trainer.save(output_dir)
    
    # 2. Connection to Tokenizer: Load the newly trained model
    print("\n--- Testing Newly Trained Tokenizer ---")
    tokenizer = parallel_bpe.BpeTokenizer()
    tokenizer.load_vocab(os.path.join(output_dir, "vocab.json"))
    tokenizer.load_merges(os.path.join(output_dir, "merges.txt"))
    
    test_text = "The quick brown fox jumps over the lazy dog."
    tokens = tokenizer.encode(test_text)
    decoded = tokenizer.decode(tokens)
    
    print(f"Text: {test_text}")
    print(f"Tokens: {tokens}")
    print(f"Decoded: {decoded}")

if __name__ == "__main__":
    main()
