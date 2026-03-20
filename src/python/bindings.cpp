#include <pybind11/pybind11.h>
#include <pybind11/stl.h>
#include "bpe/tokenizer/bpe_tokenizer.hpp"
#include "bpe/trainer/streaming_trainer.hpp"
#include "bpe/infrastructure/metrics.hpp"
#include <map>

namespace py = pybind11;

py::dict get_infrastructure_metrics() {
    auto snapshot = bpe::infrastructure::MetricsRegistry::instance().get_snapshot();
    py::dict d;
    d["total_tokens"] = snapshot.total_tokens;
    d["avg_ms_per_doc"] = snapshot.avg_ms_per_doc;
    d["throughput_tps"] = snapshot.throughput_tps;
    d["cache_hit_rate"] = snapshot.cache_hit_rate;
    return d;
}

PYBIND11_MODULE(aegis_tokenizer, m) {
    m.doc() = "Parallel BPE Tokenizer Python Bindings";

    py::class_<bpe::tokenizer::BpeTokenizer>(m, "BpeTokenizer")
        .def(py::init<>())
        .def("load_vocab", &bpe::tokenizer::BpeTokenizer::load_vocab, "Load vocabulary from JSON file")
        .def("load_merges", &bpe::tokenizer::BpeTokenizer::load_merges, "Load merges from text file")
        .def("encode", &bpe::tokenizer::BpeTokenizer::encode, "Encode text into token IDs")
        .def("decode", &bpe::tokenizer::BpeTokenizer::decode, "Decode token IDs back into text")
        .def("encode_batch", &bpe::tokenizer::BpeTokenizer::encode_batch, 
             py::arg("texts"), py::arg("num_threads") = -1,
             "Encode a list of strings in parallel")
        .def("get_cache_hits", &bpe::tokenizer::BpeTokenizer::get_cache_hits)
        .def("get_cache_misses", &bpe::tokenizer::BpeTokenizer::get_cache_misses)
        .def("reset_cache_stats", &bpe::tokenizer::BpeTokenizer::reset_cache_stats);

    py::class_<bpe::trainer::StreamingBpeTrainer>(m, "BpeTrainer")
        .def(py::init<>())
        .def("train", &bpe::trainer::StreamingBpeTrainer::train, "Train BPE model on a file")
        .def("count_words_in_text", &bpe::trainer::StreamingBpeTrainer::count_words_in_text, "Count words in a chunk of text")
        .def("save", &bpe::trainer::StreamingBpeTrainer::save, "Save trained model to directory");

    m.def("get_infrastructure_metrics", &get_infrastructure_metrics, "Get global high-resolution metrics snapshot");
}
