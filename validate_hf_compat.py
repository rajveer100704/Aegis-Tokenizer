import os
from transformers import GPT2TokenizerFast
from python_wrapper import BPETokenizer

def main():
    # 1. Train a model with our C++ integrated trainer
    data_file = "data/wikitext_10k.txt"
    model_dir = "models/hf_compat_model"
    
    if not os.path.exists(data_file):
        print("Please ensure data/wikitext_10k.txt exists.")
        return

    tokenizer = BPETokenizer()
    tokenizer.train(data_file, vocab_size=1000, save_to=model_dir)

    # 2. Validate by loading into HuggingFace
    print("\nAttempting to load into HuggingFace GPT2TokenizerFast...")
    try:
        hf_tokenizer = GPT2TokenizerFast.from_pretrained(model_dir)
        print("Successfully loaded into HuggingFace!")
        
        test_text = "HuggingFace compatibility is now fully implemented."
        our_tokens = tokenizer.encode(test_text)
        hf_tokens = hf_tokenizer.encode(test_text, add_special_tokens=False)
        
        print(f"Test Text: {test_text}")
        print(f"Our Tokens: {our_tokens}")
        print(f"HF Tokens:  {hf_tokens}")
        
        if our_tokens == hf_tokens:
            print("\n✅ MATCH: Our tokenizer output matches HuggingFace exactly.")
        else:
            print("\n⚠️ MISMATCH: Outputs differ. Checking why...")
            # Common reason: HuggingFace adds special tokens by default or uses different pre-tokenization
            
    except Exception as e:
        print(f"❌ Failed to load into HuggingFace: {e}")

if __name__ == "__main__":
    main()
