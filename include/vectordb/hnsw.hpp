#pragma once

#include <cstdint>
#include <deque>
#include <memory>
#include <mutex>
#include <span>
#include <string>
#include <vector>

#include "vectordb/mmap_store.hpp"
#include "vectordb/pq.hpp"
#include "vectordb/simd_distance.hpp"

namespace vectordb {

struct HNSWConfig {
    uint32_t dim = 64;
    simd::Metric metric = simd::Metric::L2;
    uint32_t M = 16;
    uint32_t ef_construction = 128;
    uint32_t ef_search = 64;
    uint32_t pq_subspaces = 8;
    uint64_t seed = 42;
    bool use_heuristic = true;
};

struct SearchResult {
    uint64_t external_id = 0;
    uint32_t internal_id = 0;
    float distance = 0.0f;
};

class VisitedTracker {
public:
    explicit VisitedTracker(uint32_t num_nodes) : marks_(num_nodes, 0), epoch_(1) {}

    void reset(uint32_t num_nodes) {
        if (marks_.size() < num_nodes) {
            marks_.assign(num_nodes, 0);
            epoch_ = 1;
            return;
        }
        ++epoch_;
        if (epoch_ == 0) {
            std::fill(marks_.begin(), marks_.end(), 0);
            epoch_ = 1;
        }
    }

    bool try_visit(uint32_t node_id) noexcept {
        if (marks_[node_id] == epoch_) {
            return false;
        }
        marks_[node_id] = epoch_;
        return true;
    }

private:
    std::vector<uint32_t> marks_;
    uint32_t epoch_ = 1;
};

class VisitedPool {
public:
    explicit VisitedPool(uint32_t initial_nodes = 0)
        : mu_(std::make_unique<std::mutex>()), num_nodes_(initial_nodes) {}

    VisitedPool(const VisitedPool&) = delete;
    VisitedPool& operator=(const VisitedPool&) = delete;
    VisitedPool(VisitedPool&&) noexcept = default;
    VisitedPool& operator=(VisitedPool&&) noexcept = default;

    void resize(uint32_t num_nodes) {
        std::lock_guard<std::mutex> lock(*mu_);
        num_nodes_ = num_nodes;
    }

    std::unique_ptr<VisitedTracker> acquire() {
        std::lock_guard<std::mutex> lock(*mu_);
        if (pool_.empty()) {
            return std::make_unique<VisitedTracker>(num_nodes_);
        }
        auto tracker = std::move(pool_.back());
        pool_.pop_back();
        tracker->reset(num_nodes_);
        return tracker;
    }

    void release(std::unique_ptr<VisitedTracker> tracker) {
        std::lock_guard<std::mutex> lock(*mu_);
        pool_.push_back(std::move(tracker));
    }

private:
    std::unique_ptr<std::mutex> mu_;
    std::deque<std::unique_ptr<VisitedTracker>> pool_;
    uint32_t num_nodes_ = 0;
};

class HNSWIndex {
public:
    explicit HNSWIndex(HNSWConfig config);

    uint32_t add(uint64_t external_id, std::span<const float> vec);
    void build(std::span<const float> flat_vectors, std::span<const uint64_t> external_ids);

    PQStats train_pq(uint32_t max_iters = 25);

    std::vector<SearchResult> search_exact(
        std::span<const float> query, uint32_t k, uint32_t ef = 0) const;

    std::vector<SearchResult> search_pq8(
        std::span<const float> query,
        uint32_t k,
        uint32_t ef = 0,
        uint32_t rerank_factor = 4) const;

    std::vector<SearchResult> search_brute_force(
        std::span<const float> query, uint32_t k) const;

    void save(const std::string& path) const;

    uint32_t size() const noexcept { return static_cast<uint32_t>(ext_ids_.size()); }
    uint32_t max_level() const noexcept { return max_level_; }
    uint32_t entry_point() const noexcept { return entry_point_; }
    bool has_pq() const noexcept { return has_pq_; }
    const HNSWConfig& config() const noexcept { return config_; }
    const ProductQuantizer& pq() const noexcept { return pq_; }
    std::span<const float> vector_at(uint32_t internal_id) const noexcept;
    uint64_t external_id_at(uint32_t internal_id) const noexcept { return ext_ids_[internal_id]; }
    std::span<const uint32_t> l0_neighbors(uint32_t internal_id) const noexcept {
        return l0_links_[internal_id];
    }

private:
    HNSWConfig config_;
    uint32_t max_m_ = 16;
    uint32_t max_m0_ = 32;
    double level_mult_ = 0.0;
    uint64_t rng_state_ = 42;

    uint32_t max_level_ = 0;
    uint32_t entry_point_ = UINT32_MAX;

    std::vector<float> vectors_;
    std::vector<uint64_t> ext_ids_;
    std::vector<uint32_t> levels_;
    std::vector<std::vector<uint32_t>> l0_links_;
    std::vector<std::vector<std::vector<uint32_t>>> upper_links_;

    ProductQuantizer pq_;
    std::vector<uint8_t> pq_codes_;
    bool has_pq_ = false;

    mutable VisitedPool visited_pool_;

    uint32_t sample_level();
    float node_distance(uint32_t a, uint32_t b) const noexcept;
    float query_distance(std::span<const float> query, uint32_t id) const noexcept;

    uint32_t greedy_search_layer(
        std::span<const float> query, uint32_t entry, uint32_t level) const;

    struct Candidate {
        float dist;
        uint32_t id;
    };

    std::vector<Candidate> search_layer(
        std::span<const float> query, uint32_t entry, uint32_t ef, uint32_t level) const;

    std::vector<uint32_t> select_neighbors(
        std::vector<Candidate>& candidates, uint32_t max_deg) const;

    void link_and_shrink(uint32_t src, uint32_t dst, uint32_t level, uint32_t max_deg);
    std::vector<uint32_t>& neighbor_vec(uint32_t id, uint32_t level);
    const std::vector<uint32_t>& neighbor_vec(uint32_t id, uint32_t level) const;
};

class MMapHNSWIndex {
public:
    static MMapHNSWIndex open(const std::string& path);
    void close() noexcept { region_.close(); }

    std::vector<SearchResult> search_exact(
        std::span<const float> query, uint32_t k, uint32_t ef = 64) const;

    std::vector<SearchResult> search_pq8(
        std::span<const float> query,
        uint32_t k,
        uint32_t ef = 64,
        uint32_t rerank_factor = 4) const;

    std::vector<SearchResult> search_brute_force(
        std::span<const float> query, uint32_t k) const;

    uint64_t size() const noexcept { return header_.num_vectors; }
    uint64_t dim() const noexcept { return header_.dim; }
    uint32_t m_hnsw() const noexcept { return header_.m_hnsw; }
    uint32_t max_level() const noexcept { return header_.max_level; }
    bool has_pq() const noexcept { return (header_.flags & 1U) != 0; }
    simd::Metric metric() const noexcept { return static_cast<simd::Metric>(header_.metric); }
    std::size_t file_size_bytes() const noexcept { return region_.size(); }
    double pq_compression_ratio() const noexcept;
    std::span<const float> vector_at(uint32_t internal_id) const noexcept;
    uint64_t external_id_at(uint32_t internal_id) const noexcept { return ext_ids_[internal_id]; }

private:
    MMapRegion region_;
    VDBHeader header_{};
    ProductQuantizer pq_;

    const float* vectors_ = nullptr;
    const uint8_t* pq_codes_ = nullptr;
    const uint32_t* levels_ = nullptr;
    const uint32_t* l0_links_ = nullptr;
    const uint64_t* upper_offsets_ = nullptr;
    const uint32_t* upper_links_ = nullptr;
    const uint64_t* ext_ids_ = nullptr;
    uint32_t l0_stride_ = 0;
    uint32_t upper_stride_ = 0;

    mutable VisitedPool visited_pool_;

    std::span<const uint32_t> get_neighbors(uint32_t id, uint32_t level) const noexcept;
    float query_fp32_dist(std::span<const float> query, uint32_t id) const noexcept;
    uint32_t greedy_search_layer(
        std::span<const float> query, uint32_t entry, uint32_t level) const;
};

}  // namespace vectordb
