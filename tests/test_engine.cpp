#include <algorithm>
#include <cassert>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <filesystem>
#include <fstream>
#include <iostream>
#include <random>
#include <sstream>
#include <stdexcept>
#include <string>
#include <vector>

#include "vectordb/hnsw.hpp"
#include "vectordb/mmap_store.hpp"
#include "vectordb/pq.hpp"
#include "vectordb/simd_distance.hpp"

namespace {

using vectordb::HNSWConfig;
using vectordb::HNSWIndex;
using vectordb::MMapHNSWIndex;
using vectordb::ProductQuantizer;
using vectordb::SearchResult;
using vectordb::simd::Metric;

#define CHECK(cond)                                                                      \
    do {                                                                                 \
        if (!(cond)) {                                                                   \
            std::cerr << "ASSERTION FAILED at " << __FILE__ << ":" << __LINE__           \
                      << " -> " << #cond << "\n";                                        \
            std::exit(1);                                                                \
        }                                                                                \
    } while (0)

struct DatasetSplit {
    std::vector<float> corpus;
    std::vector<float> queries;
};

DatasetSplit make_clustered_split(
    uint32_t num_vectors,
    uint32_t num_queries,
    uint32_t dim,
    uint32_t num_clusters,
    uint64_t seed) {
    std::mt19937_64 rng(seed);
    std::normal_distribution<float> norm_dist(0.0f, 1.0f);
    std::normal_distribution<float> jitter_dist(0.0f, 0.05f);

    std::vector<float> centroids(static_cast<std::size_t>(num_clusters) * dim);
    for (uint32_t c = 0; c < num_clusters; ++c) {
        float norm_sq = 0.0f;
        for (uint32_t d = 0; d < dim; ++d) {
            const float val = norm_dist(rng);
            centroids[static_cast<std::size_t>(c) * dim + d] = val;
            norm_sq += val * val;
        }
        const float inv = 1.0f / std::sqrt(norm_sq);
        for (uint32_t d = 0; d < dim; ++d) {
            centroids[static_cast<std::size_t>(c) * dim + d] *= inv;
        }
    }

    auto sample_points = [&](uint32_t count) {
        std::vector<float> data(static_cast<std::size_t>(count) * dim);
        for (uint32_t i = 0; i < count; ++i) {
            const uint32_t c = i % num_clusters;
            float norm_sq = 0.0f;
            for (uint32_t d = 0; d < dim; ++d) {
                const float val = centroids[static_cast<std::size_t>(c) * dim + d] + jitter_dist(rng);
                data[static_cast<std::size_t>(i) * dim + d] = val;
                norm_sq += val * val;
            }
            const float inv = 1.0f / std::sqrt(norm_sq);
            for (uint32_t d = 0; d < dim; ++d) {
                data[static_cast<std::size_t>(i) * dim + d] *= inv;
            }
        }
        return data;
    };

    return {sample_points(num_vectors), sample_points(num_queries)};
}

std::vector<float> make_clustered_dataset(
    uint32_t num_vectors, uint32_t dim, uint32_t num_clusters, uint64_t seed) {
    return make_clustered_split(num_vectors, 0, dim, num_clusters, seed).corpus;
}

double recall_at_k(
    const std::vector<SearchResult>& approx,
    const std::vector<SearchResult>& truth,
    uint32_t k) {
    const std::size_t n = std::min<std::size_t>(k, truth.size());
    if (n == 0) {
        return 1.0;
    }
    std::size_t hits = 0;
    for (std::size_t i = 0; i < std::min<std::size_t>(k, approx.size()); ++i) {
        for (std::size_t j = 0; j < n; ++j) {
            if (approx[i].external_id == truth[j].external_id) {
                ++hits;
                break;
            }
        }
    }
    return static_cast<double>(hits) / static_cast<double>(n);
}

void test_simd_numerical_parity() {
    std::mt19937_64 rng(101);
    std::uniform_real_distribution<float> dist(-2.5f, 2.5f);

    const std::vector<uint32_t> dims = {1, 3, 7, 8, 15, 16, 24, 31, 64, 131};
    for (uint32_t d : dims) {
        std::vector<float> a(d);
        std::vector<float> b(d);
        for (uint32_t i = 0; i < d; ++i) {
            a[i] = dist(rng);
            b[i] = dist(rng);
        }
        const float l2_s = vectordb::simd::l2_squared_scalar(a, b);
        const float l2_d = vectordb::simd::l2_squared(a, b);
        const float ip_s = vectordb::simd::inner_product_scalar(a, b);
        const float ip_d = vectordb::simd::inner_product(a, b);
        CHECK(std::abs(l2_s - l2_d) < 1e-3f);
        CHECK(std::abs(ip_s - ip_d) < 1e-3f);
        CHECK(vectordb::simd::l2_squared(a, a) < 1e-6f);
        CHECK(vectordb::simd::cosine_distance(a, a) < 1e-5f);
    }
    std::cout << "[PASS] test_simd_numerical_parity (backend="
              << vectordb::simd::active_backend() << ")\n";
}

void test_pq8_quantization_and_adc_invariants() {
    constexpr uint32_t N = 1024;
    constexpr uint32_t D = 64;
    constexpr uint32_t M_PQ = 8;
    const auto data = make_clustered_dataset(N, D, 16, 777);

    ProductQuantizer pq(D, M_PQ, 256);
    pq.train(data, N, 25, 42);
    CHECK(pq.active_centroids() == 256);

    const auto codes = pq.encode_batch(data, N);
    CHECK(codes.size() == static_cast<std::size_t>(N) * M_PQ);

    const auto stats = pq.evaluate(data, N, codes);
    CHECK(stats.compression_ratio == 32.0);
    CHECK(stats.sqnr_db > 10.0);
    CHECK(stats.reconstruction_mse < 0.005);

    // Verify ADC L2 distance matches exact L2 distance between query and decoded vector!
    std::vector<float> query(data.begin(), data.begin() + D);
    query[0] += 0.15f;
    std::vector<float> lut;
    pq.compute_distance_table(Metric::L2, query, lut);

    for (uint32_t i = 0; i < 32; ++i) {
        const std::span<const uint8_t> code(codes.data() + i * M_PQ, M_PQ);
        const float adc_d = pq.adc_distance(Metric::L2, lut, 1.0f, code);
        const auto recon = pq.decode(code);
        const float exact_recon_d = vectordb::simd::l2_squared(query, recon);
        CHECK(std::abs(adc_d - exact_recon_d) < 1e-4f);
    }

    // Verify Cosine ADC matches decoded Cosine distance!
    std::vector<float> cos_lut;
    pq.compute_distance_table(Metric::Cosine, query, cos_lut);
    const float q_norm = std::sqrt(vectordb::simd::norm_squared(query));
    for (uint32_t i = 0; i < 32; ++i) {
        const std::span<const uint8_t> code(codes.data() + i * M_PQ, M_PQ);
        const float adc_cos = pq.adc_distance(Metric::Cosine, cos_lut, q_norm, code);
        const auto recon = pq.decode(code);
        const float exact_recon_cos = vectordb::simd::cosine_distance(query, recon);
        CHECK(std::abs(adc_cos - exact_recon_cos) < 1e-4f);
    }

    std::cout << "[PASS] test_pq8_quantization_and_adc_invariants (SQNR="
              << stats.sqnr_db << " dB, MSE=" << stats.reconstruction_mse << ")\n";
}

void test_hnsw_mmap_roundtrip_and_recall() {
    constexpr uint32_t N = 1000;
    constexpr uint32_t Q = 50;
    constexpr uint32_t D = 64;
    const auto split = make_clustered_split(N, Q, D, 16, 2026);
    const auto& data = split.corpus;
    const auto& queries = split.queries;
    std::vector<uint64_t> ids(N);
    for (uint32_t i = 0; i < N; ++i) {
        ids[i] = 10000ULL + i;
    }

    HNSWConfig cfg;
    cfg.dim = D;
    cfg.metric = Metric::L2;
    cfg.M = 16;
    cfg.ef_construction = 128;
    cfg.ef_search = 64;
    cfg.pq_subspaces = 8;
    cfg.seed = 42;

    HNSWIndex idx(cfg);
    idx.build(data, ids);
    const auto pq_stats = idx.train_pq(25);
    CHECK(pq_stats.active_centroids == 256);

    const std::string vdb_path = (std::filesystem::temp_directory_path() / "test_hnsw_1000.vdb").string();
    idx.save(vdb_path);

    MMapHNSWIndex mmap_idx = MMapHNSWIndex::open(vdb_path);
    CHECK(mmap_idx.size() == N);
    CHECK(mmap_idx.dim() == D);
    CHECK(mmap_idx.has_pq());
    CHECK(mmap_idx.pq_compression_ratio() == 32.0);

    double mem_exact_recall = 0.0;
    double mmap_exact_recall = 0.0;
    double mmap_pq8_raw_recall = 0.0;
    double mmap_pq8_rerank_recall = 0.0;

    for (uint32_t q_i = 0; q_i < Q; ++q_i) {
        const std::span<const float> q(queries.data() + q_i * D, D);
        const auto truth = mmap_idx.search_brute_force(q, 10);
        const auto mem_exact = idx.search_exact(q, 10, 64);
        const auto disk_exact = mmap_idx.search_exact(q, 10, 64);
        const auto disk_pq8_raw = mmap_idx.search_pq8(q, 10, 64, 1);
        const auto disk_pq8_rerank = mmap_idx.search_pq8(q, 10, 80, 6);

        // In-memory and mmap HNSW must produce identical top-10 IDs and distances
        CHECK(mem_exact.size() == 10 && disk_exact.size() == 10);
        for (std::size_t j = 0; j < 10; ++j) {
            CHECK(mem_exact[j].external_id == disk_exact[j].external_id);
            CHECK(std::abs(mem_exact[j].distance - disk_exact[j].distance) < 1e-6f);
        }
        // Sorted ascending invariant
        for (std::size_t j = 1; j < disk_pq8_rerank.size(); ++j) {
            CHECK(disk_pq8_rerank[j - 1].distance <= disk_pq8_rerank[j].distance);
        }

        mem_exact_recall += recall_at_k(mem_exact, truth, 10);
        mmap_exact_recall += recall_at_k(disk_exact, truth, 10);
        mmap_pq8_raw_recall += recall_at_k(disk_pq8_raw, truth, 10);
        mmap_pq8_rerank_recall += recall_at_k(disk_pq8_rerank, truth, 10);
    }

    mem_exact_recall /= static_cast<double>(Q);
    mmap_exact_recall /= static_cast<double>(Q);
    mmap_pq8_raw_recall /= static_cast<double>(Q);
    mmap_pq8_rerank_recall /= static_cast<double>(Q);

    std::cout << "  [INFO] Exact R@10=" << mmap_exact_recall
              << " PQ8_Raw R@10=" << mmap_pq8_raw_recall
              << " PQ8+Rerank R@10=" << mmap_pq8_rerank_recall << "\n";
    CHECK(mmap_exact_recall >= 0.95);
    CHECK(mmap_pq8_rerank_recall >= 0.90);
    CHECK(mmap_pq8_rerank_recall >= mmap_pq8_raw_recall);

    mmap_idx.close();
    std::filesystem::remove(vdb_path);
    std::cout << "[PASS] test_hnsw_mmap_roundtrip_and_recall (Exact R@10="
              << mmap_exact_recall << ", PQ8+Rerank R@10=" << mmap_pq8_rerank_recall << ")\n";
}

void test_cosine_and_inner_product_metrics() {
    constexpr uint32_t N = 256;
    constexpr uint32_t D = 32;
    const auto data = make_clustered_dataset(N, D, 8, 555);
    std::vector<uint64_t> ids(N);
    for (uint32_t i = 0; i < N; ++i) {
        ids[i] = i;
    }

    for (Metric m : {Metric::Cosine, Metric::InnerProduct}) {
        HNSWConfig cfg{D, m, 16, 128, 64, 4, 7, true};
        HNSWIndex idx(cfg);
        idx.build(data, ids);
        idx.train_pq(20);

        const std::string p = (std::filesystem::temp_directory_path() / "test_metric.vdb").string();
        idx.save(p);
        auto mmap_idx = MMapHNSWIndex::open(p);
        CHECK(mmap_idx.metric() == m);

        double r_sum = 0.0;
        for (uint32_t q = 0; q < 25; ++q) {
            const std::span<const float> vec(data.data() + q * D, D);
            const auto truth = mmap_idx.search_brute_force(vec, 10);
            const auto approx = mmap_idx.search_pq8(vec, 10, 64, 4);
            r_sum += recall_at_k(approx, truth, 10);
        }
        CHECK((r_sum / 25.0) >= 0.92);
        mmap_idx.close();
        std::filesystem::remove(p);
    }
    std::cout << "[PASS] test_cosine_and_inner_product_metrics\n";
}

void test_edge_cases_and_crc_corruption() {
    // 1. Empty index save/open/search
    const std::string empty_path = (std::filesystem::temp_directory_path() / "test_empty.vdb").string();
    {
        HNSWConfig cfg{16, Metric::L2, 8, 32, 16, 4, 1, true};
        HNSWIndex empty(cfg);
        empty.save(empty_path);
        const auto mmap_empty = MMapHNSWIndex::open(empty_path);
        CHECK(mmap_empty.size() == 0);
        std::vector<float> q(16, 0.0f);
        CHECK(mmap_empty.search_exact(q, 5, 16).empty());
        CHECK(mmap_empty.search_brute_force(q, 5).empty());
    }
    std::filesystem::remove(empty_path);

    // 2. Single-vector index + k > N
    const std::string one_path = (std::filesystem::temp_directory_path() / "test_one.vdb").string();
    {
        HNSWConfig cfg{8, Metric::L2, 4, 16, 16, 2, 1, true};
        HNSWIndex one(cfg);
        std::vector<float> v = {1, 0, 0, 0, 0, 0, 0, 0};
        one.add(999, v);
        one.train_pq(10);
        one.save(one_path);

        const auto mmap_one = MMapHNSWIndex::open(one_path);
        const auto res = mmap_one.search_pq8(v, 10, 16, 2);
        CHECK(res.size() == 1);
        CHECK(res[0].external_id == 999);
        CHECK(res[0].distance < 1e-6f);
    }

    // 3. Corrupted byte in header must trigger CRC32 failure
    {
        std::fstream fs(one_path, std::ios::binary | std::ios::in | std::ios::out);
        fs.seekp(16);
        char b = 0;
        fs.read(&b, 1);
        b ^= static_cast<char>(0xFF);
        fs.seekp(16);
        fs.write(&b, 1);
        fs.close();

        bool caught = false;
        try {
            auto bad = MMapHNSWIndex::open(one_path);
            (void)bad;
        } catch (const std::runtime_error&) {
            caught = true;
        }
        CHECK(caught);
    }
    std::filesystem::remove(one_path);
    std::cout << "[PASS] test_edge_cases_and_crc_corruption\n";
}

}  // namespace

int main() {
    test_simd_numerical_parity();
    test_pq8_quantization_and_adc_invariants();
    test_hnsw_mmap_roundtrip_and_recall();
    test_cosine_and_inner_product_metrics();
    test_edge_cases_and_crc_corruption();
    std::cout << "ALL C++20 VECTORDB TESTS PASSED\n";
    return 0;
}
