#include <algorithm>
#include <chrono>
#include <cctype>
#include <cstdint>
#include <fstream>
#include <iomanip>
#include <iostream>
#include <numeric>
#include <sstream>
#include <string>
#include <vector>

#include "vectordb/hnsw.hpp"
#include "vectordb/simd_distance.hpp"

namespace {

struct CorpusRecord {
    uint64_t id = 0;
    uint32_t cluster = 0;
    std::string category;
    std::string title;
    std::vector<float> vec;
};

std::vector<std::string> split_csv_line(const std::string& line) {
    std::vector<std::string> cols;
    std::string cur;
    bool in_quotes = false;
    for (char ch : line) {
        if (ch == '"') {
            in_quotes = !in_quotes;
        } else if (ch == ',' && !in_quotes) {
            cols.push_back(cur);
            cur.clear();
        } else {
            cur.push_back(ch);
        }
    }
    cols.push_back(cur);
    return cols;
}

std::vector<CorpusRecord> load_corpus_csv(const std::string& path) {
    std::ifstream ifs(path);
    if (!ifs.is_open()) {
        throw std::runtime_error("Cannot open corpus CSV: " + path);
    }

    std::string header;
    if (!std::getline(ifs, header)) {
        throw std::runtime_error("Empty corpus CSV: " + path);
    }
    const auto header_cols = split_csv_line(header);
    if (header_cols.size() < 5) {
        throw std::runtime_error("Corpus CSV must have id,cluster,category,title,v0...");
    }
    const std::size_t dim = header_cols.size() - 4;

    std::vector<CorpusRecord> records;
    std::string line;
    while (std::getline(ifs, line)) {
        if (line.empty()) {
            continue;
        }
        if (!line.empty() && line.back() == '\r') {
            line.pop_back();
        }
        const auto cols = split_csv_line(line);
        if (cols.size() != 4 + dim) {
            continue;
        }
        CorpusRecord rec;
        rec.id = std::stoull(cols[0]);
        rec.cluster = static_cast<uint32_t>(std::stoul(cols[1]));
        rec.category = cols[2];
        rec.title = cols[3];
        rec.vec.resize(dim);
        for (std::size_t j = 0; j < dim; ++j) {
            rec.vec[j] = std::stof(cols[4 + j]);
        }
        records.push_back(std::move(rec));
    }
    return records;
}

double compute_recall_at_k(
    const std::vector<vectordb::SearchResult>& approx,
    const std::vector<vectordb::SearchResult>& truth,
    uint32_t k) {
    if (truth.empty()) {
        return 1.0;
    }
    const std::size_t denom = std::min<std::size_t>(k, truth.size());
    std::size_t hits = 0;
    for (std::size_t i = 0; i < std::min<std::size_t>(k, approx.size()); ++i) {
        for (std::size_t j = 0; j < denom; ++j) {
            if (approx[i].external_id == truth[j].external_id) {
                ++hits;
                break;
            }
        }
    }
    return static_cast<double>(hits) / static_cast<double>(denom);
}

std::string json_escape(const std::string& s) {
    std::string out;
    out.reserve(s.size() + 4);
    for (char c : s) {
        if (c == '"' || c == '\\') {
            out.push_back('\\');
        }
        out.push_back(c);
    }
    return out;
}

std::string extract_json_string(const std::string& line, const std::string& key, const std::string& fallback) {
    const std::string pat = "\"" + key + "\"";
    const std::size_t pos = line.find(pat);
    if (pos == std::string::npos) {
        return fallback;
    }
    const std::size_t colon = line.find(':', pos + pat.size());
    if (colon == std::string::npos) {
        return fallback;
    }
    const std::size_t q1 = line.find('"', colon + 1);
    if (q1 == std::string::npos) {
        return fallback;
    }
    const std::size_t q2 = line.find('"', q1 + 1);
    if (q2 == std::string::npos) {
        return fallback;
    }
    return line.substr(q1 + 1, q2 - q1 - 1);
}

uint32_t extract_json_uint(const std::string& line, const std::string& key, uint32_t fallback) {
    const std::string pat = "\"" + key + "\"";
    const std::size_t pos = line.find(pat);
    if (pos == std::string::npos) {
        return fallback;
    }
    const std::size_t colon = line.find(':', pos + pat.size());
    if (colon == std::string::npos) {
        return fallback;
    }
    std::size_t p = colon + 1;
    while (p < line.size() && std::isspace(static_cast<unsigned char>(line[p]))) {
        ++p;
    }
    if (p >= line.size() || !std::isdigit(static_cast<unsigned char>(line[p]))) {
        return fallback;
    }
    return static_cast<uint32_t>(std::stoul(line.substr(p)));
}

std::vector<float> extract_json_float_array(const std::string& line, const std::string& key) {
    const std::string pat = "\"" + key + "\"";
    const std::size_t pos = line.find(pat);
    if (pos == std::string::npos) {
        return {};
    }
    const std::size_t lb = line.find('[', pos + pat.size());
    const std::size_t rb = (lb == std::string::npos) ? std::string::npos : line.find(']', lb + 1);
    if (lb == std::string::npos || rb == std::string::npos) {
        return {};
    }
    std::vector<float> vals;
    std::stringstream ss(line.substr(lb + 1, rb - lb - 1));
    std::string tok;
    while (std::getline(ss, tok, ',')) {
        if (!tok.empty()) {
            vals.push_back(std::stof(tok));
        }
    }
    return vals;
}

int run_benchmark(
    const std::string& corpus_path,
    const std::string& index_path,
    uint32_t m_hnsw,
    uint32_t ef_construction,
    uint32_t ef_search,
    uint32_t pq_subspaces,
    bool emit_json) {
    const auto records = load_corpus_csv(corpus_path);
    if (records.empty()) {
        throw std::runtime_error("Corpus CSV contained 0 rows");
    }
    const uint32_t dim = static_cast<uint32_t>(records.front().vec.size());
    const uint32_t n = static_cast<uint32_t>(records.size());

    std::vector<float> flat;
    flat.reserve(static_cast<std::size_t>(n) * dim);
    std::vector<uint64_t> ids;
    ids.reserve(n);
    for (const auto& r : records) {
        flat.insert(flat.end(), r.vec.begin(), r.vec.end());
        ids.push_back(r.id);
    }

    vectordb::HNSWConfig cfg;
    cfg.dim = dim;
    cfg.metric = vectordb::simd::Metric::L2;
    cfg.M = m_hnsw;
    cfg.ef_construction = ef_construction;
    cfg.ef_search = ef_search;
    cfg.pq_subspaces = pq_subspaces;
    cfg.seed = 42;

    const auto t0 = std::chrono::steady_clock::now();
    vectordb::HNSWIndex builder(cfg);
    builder.build(flat, ids);
    const auto t1 = std::chrono::steady_clock::now();
    const auto pq_stats = builder.train_pq(25);
    const auto t2 = std::chrono::steady_clock::now();
    builder.save(index_path);
    const auto t3 = std::chrono::steady_clock::now();

    const auto mmap_idx = vectordb::MMapHNSWIndex::open(index_path);

    const uint32_t k = std::min<uint32_t>(10, n);
    double exact_recall_sum = 0.0;
    double pq_recall_sum = 0.0;
    std::vector<double> exact_lat_us;
    std::vector<double> pq_lat_us;
    exact_lat_us.reserve(n);
    pq_lat_us.reserve(n);

    for (uint32_t i = 0; i < n; ++i) {
        const std::span<const float> q(flat.data() + static_cast<std::size_t>(i) * dim, dim);
        const auto truth = mmap_idx.search_brute_force(q, k);

        const auto qs0 = std::chrono::steady_clock::now();
        const auto exact_res = mmap_idx.search_exact(q, k, ef_search);
        const auto qs1 = std::chrono::steady_clock::now();

        const auto pq_res = mmap_idx.search_pq8(q, k, ef_search, 4);
        const auto qs2 = std::chrono::steady_clock::now();

        exact_lat_us.push_back(
            std::chrono::duration<double, std::micro>(qs1 - qs0).count());
        pq_lat_us.push_back(
            std::chrono::duration<double, std::micro>(qs2 - qs1).count());

        exact_recall_sum += compute_recall_at_k(exact_res, truth, k);
        pq_recall_sum += compute_recall_at_k(pq_res, truth, k);
    }

    auto percentile = [](std::vector<double> vals, double p) {
        std::sort(vals.begin(), vals.end());
        const std::size_t idx = static_cast<std::size_t>(p * static_cast<double>(vals.size() - 1));
        return vals[idx];
    };

    const double build_ms = std::chrono::duration<double, std::milli>(t1 - t0).count();
    const double pq_ms = std::chrono::duration<double, std::milli>(t2 - t1).count();
    const double save_ms = std::chrono::duration<double, std::milli>(t3 - t2).count();
    const double exact_recall = exact_recall_sum / static_cast<double>(n);
    const double pq_recall = pq_recall_sum / static_cast<double>(n);
    const double exact_p50 = percentile(exact_lat_us, 0.50);
    const double exact_p99 = percentile(exact_lat_us, 0.99);
    const double pq_p50 = percentile(pq_lat_us, 0.50);
    const double pq_p99 = percentile(pq_lat_us, 0.99);

    if (emit_json) {
        std::cout << std::fixed << std::setprecision(4)
                  << "{"
                  << "\"simd_backend\":\"" << vectordb::simd::active_backend() << "\","
                  << "\"num_vectors\":" << mmap_idx.size() << ","
                  << "\"dim\":" << mmap_idx.dim() << ","
                  << "\"m_hnsw\":" << mmap_idx.m_hnsw() << ","
                  << "\"max_level\":" << mmap_idx.max_level() << ","
                  << "\"pq_subspaces\":" << pq_subspaces << ","
                  << "\"pq_active_centroids\":" << pq_stats.active_centroids << ","
                  << "\"pq_compression_ratio\":" << pq_stats.compression_ratio << ","
                  << "\"pq_sqnr_db\":" << pq_stats.sqnr_db << ","
                  << "\"pq_mse\":" << std::setprecision(6) << pq_stats.reconstruction_mse << ","
                  << std::setprecision(4)
                  << "\"file_size_bytes\":" << mmap_idx.file_size_bytes() << ","
                  << "\"build_ms\":" << build_ms << ","
                  << "\"pq_train_ms\":" << pq_ms << ","
                  << "\"save_ms\":" << save_ms << ","
                  << "\"exact_recall_at_10\":" << exact_recall << ","
                  << "\"pq8_rerank_recall_at_10\":" << pq_recall << ","
                  << "\"exact_p50_us\":" << exact_p50 << ","
                  << "\"exact_p99_us\":" << exact_p99 << ","
                  << "\"pq8_p50_us\":" << pq_p50 << ","
                  << "\"pq8_p99_us\":" << pq_p99
                  << "}\n";
    } else {
        std::cout << "VectorDB C++20 HNSW + PQ8 + mmap Benchmark\n"
                  << "  SIMD Backend         : " << vectordb::simd::active_backend() << "\n"
                  << "  Corpus               : " << mmap_idx.size() << " vectors x " << mmap_idx.dim() << "D\n"
                  << "  MMap File Size       : " << mmap_idx.file_size_bytes() << " bytes\n"
                  << "  PQ8 Compression      : " << pq_stats.compression_ratio << "x (SQNR "
                  << std::fixed << std::setprecision(2) << pq_stats.sqnr_db << " dB)\n"
                  << "  Build / PQ / Save    : " << build_ms << " ms / " << pq_ms << " ms / " << save_ms << " ms\n"
                  << "  Exact HNSW Recall@10 : " << std::setprecision(4) << exact_recall
                  << " (p50=" << exact_p50 << " us, p99=" << exact_p99 << " us)\n"
                  << "  PQ8+Rerank Recall@10 : " << pq_recall
                  << " (p50=" << pq_p50 << " us, p99=" << pq_p99 << " us)\n";
    }
    return 0;
}

int run_serve_stdio(const std::string& index_path) {
    const auto mmap_idx = vectordb::MMapHNSWIndex::open(index_path);
    std::string line;
    while (std::getline(std::cin, line)) {
        if (line.empty()) {
            continue;
        }
        const std::string cmd = extract_json_string(line, "cmd", "search");
        if (cmd == "quit") {
            std::cout << "{\"ok\":true}\n" << std::flush;
            break;
        }
        if (cmd == "stats") {
            std::cout << "{"
                      << "\"ok\":true,"
                      << "\"simd_backend\":\"" << vectordb::simd::active_backend() << "\","
                      << "\"num_vectors\":" << mmap_idx.size() << ","
                      << "\"dim\":" << mmap_idx.dim() << ","
                      << "\"m_hnsw\":" << mmap_idx.m_hnsw() << ","
                      << "\"max_level\":" << mmap_idx.max_level() << ","
                      << "\"has_pq\":" << (mmap_idx.has_pq() ? "true" : "false") << ","
                      << "\"pq_compression_ratio\":" << mmap_idx.pq_compression_ratio() << ","
                      << "\"file_size_bytes\":" << mmap_idx.file_size_bytes()
                      << "}\n" << std::flush;
            continue;
        }
        if (cmd == "search") {
            try {
                const std::string mode = extract_json_string(line, "mode", "pq8");
                const uint32_t k = extract_json_uint(line, "k", 5);
                const uint32_t ef = extract_json_uint(line, "ef", 64);
                const uint32_t rerank = extract_json_uint(line, "rerank", 4);
                const auto query = extract_json_float_array(line, "query");

                const auto t0 = std::chrono::steady_clock::now();
                std::vector<vectordb::SearchResult> res;
                if (mode == "fp32" || mode == "exact") {
                    res = mmap_idx.search_exact(query, k, ef);
                } else if (mode == "brute_force") {
                    res = mmap_idx.search_brute_force(query, k);
                } else {
                    res = mmap_idx.search_pq8(query, k, ef, rerank);
                }
                const auto t1 = std::chrono::steady_clock::now();
                const double lat_us = std::chrono::duration<double, std::micro>(t1 - t0).count();

                std::cout << std::fixed << std::setprecision(6)
                          << "{\"ok\":true,\"latency_us\":" << lat_us << ",\"results\":[";
                for (std::size_t i = 0; i < res.size(); ++i) {
                    if (i > 0) {
                        std::cout << ",";
                    }
                    std::cout << "{\"id\":" << res[i].external_id
                              << ",\"distance\":" << res[i].distance << "}";
                }
                std::cout << "]}\n" << std::flush;
            } catch (const std::exception& ex) {
                std::cout << "{\"ok\":false,\"error\":\"" << json_escape(ex.what()) << "\"}\n"
                          << std::flush;
            }
            continue;
        }
        std::cout << "{\"ok\":false,\"error\":\"unknown command\"}\n" << std::flush;
    }
    return 0;
}

}  // namespace

int main(int argc, char** argv) {
    try {
        std::string mode = "benchmark";
        std::string corpus_path = "data/corpus_embeddings.csv";
        std::string index_path = "build/corpus.vdb";
        uint32_t m_hnsw = 16;
        uint32_t ef_construction = 128;
        uint32_t ef_search = 64;
        uint32_t pq_subspaces = 8;
        bool emit_json = false;

        for (int i = 1; i < argc; ++i) {
            const std::string arg = argv[i];
            if (arg == "--benchmark") {
                mode = "benchmark";
            } else if (arg == "--build") {
                mode = "build";
            } else if (arg == "--serve-stdio") {
                mode = "serve-stdio";
            } else if (arg == "--json") {
                emit_json = true;
            } else if (arg == "--corpus" && i + 1 < argc) {
                corpus_path = argv[++i];
            } else if (arg == "--index" && i + 1 < argc) {
                index_path = argv[++i];
            } else if (arg == "--m" && i + 1 < argc) {
                m_hnsw = static_cast<uint32_t>(std::stoul(argv[++i]));
            } else if (arg == "--ef-construction" && i + 1 < argc) {
                ef_construction = static_cast<uint32_t>(std::stoul(argv[++i]));
            } else if (arg == "--ef-search" && i + 1 < argc) {
                ef_search = static_cast<uint32_t>(std::stoul(argv[++i]));
            } else if (arg == "--pq-subspaces" && i + 1 < argc) {
                pq_subspaces = static_cast<uint32_t>(std::stoul(argv[++i]));
            }
        }

        if (mode == "serve-stdio") {
            return run_serve_stdio(index_path);
        }
        if (mode == "build") {
            const auto records = load_corpus_csv(corpus_path);
            if (records.empty()) {
                throw std::runtime_error("Empty corpus");
            }
            const uint32_t dim = static_cast<uint32_t>(records.front().vec.size());
            std::vector<float> flat;
            flat.reserve(records.size() * dim);
            std::vector<uint64_t> ids;
            ids.reserve(records.size());
            for (const auto& r : records) {
                flat.insert(flat.end(), r.vec.begin(), r.vec.end());
                ids.push_back(r.id);
            }
            vectordb::HNSWConfig cfg{
                dim, vectordb::simd::Metric::L2, m_hnsw, ef_construction, ef_search, pq_subspaces, 42, true};
            vectordb::HNSWIndex idx(cfg);
            idx.build(flat, ids);
            const auto stats = idx.train_pq(25);
            idx.save(index_path);
            if (emit_json) {
                std::cout << "{\"ok\":true,\"num_vectors\":" << idx.size()
                          << ",\"compression_ratio\":" << stats.compression_ratio << "}\n";
            }
            return 0;
        }
        return run_benchmark(
            corpus_path, index_path, m_hnsw, ef_construction, ef_search, pq_subspaces, emit_json);
    } catch (const std::exception& ex) {
        std::cerr << "Error: " << ex.what() << "\n";
        return 1;
    }
}
