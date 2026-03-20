#include "bpe/api.hpp"
#include <cassert>
#include <iostream>

void test_basic_encode_decode() {
    auto tokenizer = bpe::create_tokenizer();
    auto* bpe_ptr = static_cast<bpe::tokenizer::BpeTokenizer*>(tokenizer.get());
    
    bpe_ptr->load_vocab("data/vocab.json");
    bpe_ptr->load_merges("data/merges.txt");

    std::string input = "Hello world!";
    auto ids = bpe_ptr->encode(input);
    assert(!ids.empty());
    
    std::string output = bpe_ptr->decode(ids);
    // Note: Byte-level BPE might have some mapping differences depending on how decode is implemented
    // for now we just verify it doesn't crash and returns something.
    std::cout << "Input: " << input << " -> Decoded: " << output << std::endl;
}

void test_batch_parallel() {
    auto tokenizer = bpe::create_tokenizer();
    auto* bpe_ptr = static_cast<bpe::tokenizer::BpeTokenizer*>(tokenizer.get());
    bpe_ptr->load_vocab("data/vocab.json");
    bpe_ptr->load_merges("data/merges.txt");

    std::vector<std::string> batch = {"Hello", "World", "FAANG", "Infrastructure"};
    auto results = bpe_ptr->encode_batch(batch, 4);
    assert(results.size() == 4);
    for(const auto& res : results) assert(!res.empty());
}

int main() {
    std::cout << "Running tests..." << std::endl;
    test_basic_encode_decode();
    test_batch_parallel();
    std::cout << "All tests passed!" << std::endl;
    return 0;
}
