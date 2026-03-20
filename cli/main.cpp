#include "bpe/api.hpp"
#include <iostream>
#include <chrono>
#include <iomanip>
#include <fstream>
#include <algorithm>

using namespace std;

int main() {
    auto tokenizer = bpe::create_tokenizer();
    auto* bpe_ptr = static_cast<bpe::tokenizer::BpeTokenizer*>(tokenizer.get());

    cout << "--- FAANG-Grade BPE Tokenizer CLI ---" << endl;
    
    try {
        bpe_ptr->load_vocab("data/vocab.json");
        bpe_ptr->load_merges("data/merges.txt");
    } catch (const exception& e) {
        cerr << "Error loading assets: " << e.what() << endl;
        return 1;
    }

    // Load benchmark data
    ifstream f("data/wikitext_10k.txt");
    vector<string> texts;
    string line;
    while (getline(f, line)) {
        if (!line.empty()) texts.push_back(line);
    }
    cout << "Loaded " << texts.size() << " documents for benchmarking." << endl;

    int thread_counts[] = {1, 2, 4, 8};
    for (int threads : thread_counts) {
        bpe_ptr->reset_cache_stats();
        
        auto start = chrono::high_resolution_clock::now();
        auto results = bpe_ptr->encode_batch(texts, threads);
        auto end = chrono::high_resolution_clock::now();
        
        chrono::duration<double> diff = end - start;
        long long total_tokens = 0;
        for (const auto& r : results) total_tokens += r.size();

        cout << fixed << setprecision(2);
        cout << "\nThreads: " << threads 
             << " | Time: " << diff.count() << "s"
             << " | Throughput: " << (total_tokens / diff.count() / 1000.0) << "k tokens/s"
             << " | Cache Hit Rate: " << (bpe_ptr->get_cache_hits() * 100.0 / (bpe_ptr->get_cache_hits() + bpe_ptr->get_cache_misses())) << "%"
             << endl;
    }

    return 0;
}
