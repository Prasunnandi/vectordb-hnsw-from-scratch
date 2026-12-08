#include "vectordb/hnsw.hpp"

#include <algorithm>
#include <cmath>
#include <queue>
#include <stdexcept>

namespace vectordb {

namespace {

inline uint64_t splitmix64(uint64_t& state) noexcept {
    uint64_t z = (state += 0x9E3779B97F4A7C15ULL);
    z = (z ^ (z >> 30)) * 0xBF58476D1CE4E5B9ULL;
    z = (z ^ (z >> 27)) * 0x94D049BB133111EBULL;
    return z ^ (z >> 31);
}

inline double uniform01(uint64_t& state) noexcept {
    const uint64_t r = splitmix64(state) >> 11;
    const double u = static_cast<double>(r) * (1.0 / 9007199254740992.0);
    return std::max(u, 1e-12);
}

struct MinDistCmp {
    template <typename T>
    bool operator()(const T& a, const T& b) const noexcept {
        return a.dist > b.dist;
    }
};

struct MaxDistCmp {
    template <typename T>
    bool operator()(const T& a, const T& b) const noexcept {
        return a.dist < b.dist;
    }
};

}  // namespace

HNSWIndex::HNSWIndex(HNSWConfig config)
    : config_(config),
      max_m_(std::max(2U, config.M)),
      max_m0_(std::max(4U, config.M * 2U)),
      level_mult_(1.0 / std::log(static_cast<double>(std::max(2U, config.M)))),
      rng_state_(config.seed == 0 ? 0x123456789ABCDEF0ULL : config.seed) {
    if (config_.dim == 0) {
        throw std::invalid_argument("HNSWConfig::dim must be positive");
    }
    if (config_.ef_construction < max_m_) {
        config_.ef_construction = max_m_;
    }
}

uint32_t HNSWIndex::sample_level() {
    const double u = uniform01(rng_state_);
    const double lvl = std::floor(-std::log(u) * level_mult_);
    return static_cast<uint32_t>(std::min(lvl, 16.0));
}

std::span<const float> HNSWIndex::vector_at(uint32_t internal_id) const noexcept {
    return std::span<const float>(
        vectors_.data() + static_cast<std::size_t>(internal_id) * config_.dim, config_.dim);
}

float HNSWIndex::node_distance(uint32_t a, uint32_t b) const noexcept {
    return simd::distance(config_.metric, vector_at(a), vector_at(b));
}

float HNSWIndex::query_distance(std::span<const float> query, uint32_t id) const noexcept {
    return simd::distance(config_.metric, query, vector_at(id));
}

std::vector<uint32_t>& HNSWIndex::neighbor_vec(uint32_t id, uint32_t level) {
    if (level == 0) {
        return l0_links_[id];
    }
    return upper_links_[id][level - 1];
}

const std::vector<uint32_t>& HNSWIndex::neighbor_vec(uint32_t id, uint32_t level) const {
    if (level == 0) {
        return l0_links_[id];
    }
    return upper_links_[id][level - 1];
}

uint32_t HNSWIndex::greedy_search_layer(
    std::span<const float> query, uint32_t entry, uint32_t level) const {
    uint32_t curr = entry;
    float curr_dist = query_distance(query, curr);
    bool improved = true;

    while (improved) {
        improved = false;
        const auto& nbrs = neighbor_vec(curr, level);
        for (uint32_t nbr : nbrs) {
            const float d = query_distance(query, nbr);
            if (d < curr_dist) {
                curr_dist = d;
                curr = nbr;
                improved = true;
            }
        }
    }
    return curr;
}

std::vector<HNSWIndex::Candidate> HNSWIndex::search_layer(
    std::span<const float> query, uint32_t entry, uint32_t ef, uint32_t level) const {
    auto visited = visited_pool_.acquire();
    visited->try_visit(entry);

    const float entry_dist = query_distance(query, entry);
    std::priority_queue<Candidate, std::vector<Candidate>, MinDistCmp> cand_q;
    std::priority_queue<Candidate, std::vector<Candidate>, MaxDistCmp> top_q;

    cand_q.push({entry_dist, entry});
    top_q.push({entry_dist, entry});

    while (!cand_q.empty()) {
        const Candidate curr = cand_q.top();
        cand_q.pop();

        if (curr.dist > top_q.top().dist && top_q.size() >= ef) {
            break;
        }

        const auto& nbrs = neighbor_vec(curr.id, level);
        for (std::size_t idx = 0; idx < nbrs.size(); ++idx) {
            if (idx + 1 < nbrs.size()) {
                simd::prefetch_l1(
                    vectors_.data() + static_cast<std::size_t>(nbrs[idx + 1]) * config_.dim);
            }
            const uint32_t nbr = nbrs[idx];
            if (!visited->try_visit(nbr)) {
                continue;
            }
            const float d = query_distance(query, nbr);
            if (top_q.size() < ef || d < top_q.top().dist) {
                cand_q.push({d, nbr});
                top_q.push({d, nbr});
                if (top_q.size() > ef) {
                    top_q.pop();
                }
            }
        }
    }

    visited_pool_.release(std::move(visited));

    std::vector<Candidate> result;
    result.reserve(top_q.size());
    while (!top_q.empty()) {
        result.push_back(top_q.top());
        top_q.pop();
    }
    std::sort(result.begin(), result.end(), [](const Candidate& a, const Candidate& b) {
        return a.dist < b.dist;
    });
    return result;
}

std::vector<uint32_t> HNSWIndex::select_neighbors(
    std::vector<Candidate>& candidates, uint32_t max_deg) const {
    std::sort(candidates.begin(), candidates.end(), [](const Candidate& a, const Candidate& b) {
        return a.dist < b.dist;
    });

    if (!config_.use_heuristic || candidates.size() <= max_deg) {
        std::vector<uint32_t> simple;
        const std::size_t take = std::min<std::size_t>(candidates.size(), max_deg);
        simple.reserve(take);
        for (std::size_t i = 0; i < take; ++i) {
            simple.push_back(candidates[i].id);
        }
        return simple;
    }

    // Algorithm 4 heuristic (Malkov & Yashunin 2018) with keepPrunedConnections
    std::vector<uint32_t> selected;
    selected.reserve(max_deg);
    std::vector<uint32_t> pruned;
    pruned.reserve(candidates.size());

    for (const Candidate& e : candidates) {
        if (selected.size() >= max_deg) {
            break;
        }
        bool diverse = true;
        for (uint32_t r : selected) {
            if (node_distance(e.id, r) < e.dist) {
                diverse = false;
                break;
            }
        }
        if (diverse) {
            selected.push_back(e.id);
        } else {
            pruned.push_back(e.id);
        }
    }

    for (uint32_t p : pruned) {
        if (selected.size() >= max_deg) {
            break;
        }
        selected.push_back(p);
    }
    return selected;
}

void HNSWIndex::link_and_shrink(uint32_t src, uint32_t dst, uint32_t level, uint32_t max_deg) {
    auto& nbrs = neighbor_vec(dst, level);
    if (std::find(nbrs.begin(), nbrs.end(), src) != nbrs.end()) {
        return;
    }
    if (nbrs.size() < max_deg) {
        nbrs.push_back(src);
        return;
    }

    std::vector<Candidate> all_cands;
    all_cands.reserve(nbrs.size() + 1);
    all_cands.push_back({node_distance(dst, src), src});
    for (uint32_t existing : nbrs) {
        all_cands.push_back({node_distance(dst, existing), existing});
    }
    nbrs = select_neighbors(all_cands, max_deg);
}

uint32_t HNSWIndex::add(uint64_t external_id, std::span<const float> vec) {
    if (vec.size() != config_.dim) {
        throw std::invalid_argument("HNSWIndex::add vector dimension mismatch");
    }

    const uint32_t id = static_cast<uint32_t>(ext_ids_.size());
    const uint32_t node_level = sample_level();

    vectors_.insert(vectors_.end(), vec.begin(), vec.end());
    ext_ids_.push_back(external_id);
    levels_.push_back(node_level);
    l0_links_.emplace_back();
    upper_links_.emplace_back(node_level);
    has_pq_ = false;
    visited_pool_.resize(id + 1);

    if (id == 0) {
        entry_point_ = 0;
        max_level_ = node_level;
        return 0;
    }

    uint32_t curr = entry_point_;
    for (int lvl = static_cast<int>(max_level_); lvl > static_cast<int>(node_level); --lvl) {
        curr = greedy_search_layer(vec, curr, static_cast<uint32_t>(lvl));
    }

    const uint32_t top_connect = std::min(node_level, max_level_);
    for (int lvl = static_cast<int>(top_connect); lvl >= 0; --lvl) {
        const uint32_t u_lvl = static_cast<uint32_t>(lvl);
        const uint32_t max_deg = (u_lvl == 0) ? max_m0_ : max_m_;
        auto candidates = search_layer(vec, curr, config_.ef_construction, u_lvl);
        if (!candidates.empty()) {
            curr = candidates.front().id;
        }
        auto chosen = select_neighbors(candidates, max_deg);
        neighbor_vec(id, u_lvl) = chosen;
        for (uint32_t nbr : chosen) {
            link_and_shrink(id, nbr, u_lvl, max_deg);
        }
    }

    if (node_level > max_level_) {
        max_level_ = node_level;
        entry_point_ = id;
    }
    return id;
}

void HNSWIndex::build(
    std::span<const float> flat_vectors, std::span<const uint64_t> external_ids) {
    const std::size_t n = external_ids.size();
    if (flat_vectors.size() != n * config_.dim) {
        throw std::invalid_argument("HNSWIndex::build size mismatch");
    }
    vectors_.reserve(vectors_.size() + flat_vectors.size());
    ext_ids_.reserve(ext_ids_.size() + n);
    levels_.reserve(levels_.size() + n);
    l0_links_.reserve(l0_links_.size() + n);
    upper_links_.reserve(upper_links_.size() + n);

    for (std::size_t i = 0; i < n; ++i) {
        add(
            external_ids[i],
            flat_vectors.subspan(i * config_.dim, config_.dim));
    }
}

PQStats HNSWIndex::train_pq(uint32_t max_iters) {
    if (ext_ids_.empty()) {
        throw std::runtime_error("Cannot train PQ on empty HNSW index");
    }
    pq_ = ProductQuantizer(config_.dim, config_.pq_subspaces, ProductQuantizer::kCodebookStride);
    const uint32_t n = size();
    pq_.train(vectors_, n, max_iters, config_.seed);
    pq_codes_ = pq_.encode_batch(vectors_, n);
    has_pq_ = true;
    return pq_.evaluate(vectors_, n, pq_codes_);
}

std::vector<SearchResult> HNSWIndex::search_exact(
    std::span<const float> query, uint32_t k, uint32_t ef) const {
    if (query.size() != config_.dim) {
        throw std::invalid_argument("search_exact query dimension mismatch");
    }
    if (ext_ids_.empty() || k == 0) {
        return {};
    }

    const uint32_t ef_eff = std::max<uint32_t>({ef == 0 ? config_.ef_search : ef, k, 1U});
    uint32_t curr = entry_point_;
    for (int lvl = static_cast<int>(max_level_); lvl >= 1; --lvl) {
        curr = greedy_search_layer(query, curr, static_cast<uint32_t>(lvl));
    }
    auto candidates = search_layer(query, curr, ef_eff, 0);
    const std::size_t out_n = std::min<std::size_t>(k, candidates.size());
    std::vector<SearchResult> out;
    out.reserve(out_n);
    for (std::size_t i = 0; i < out_n; ++i) {
        const uint32_t id = candidates[i].id;
        out.push_back({ext_ids_[id], id, candidates[i].dist});
    }
    return out;
}

std::vector<SearchResult> HNSWIndex::search_pq8(
    std::span<const float> query,
    uint32_t k,
    uint32_t ef,
    uint32_t rerank_factor) const {
    if (query.size() != config_.dim) {
        throw std::invalid_argument("search_pq8 query dimension mismatch");
    }
    if (!has_pq_) {
        throw std::runtime_error("PQ8 has not been trained on this HNSWIndex");
    }
    if (ext_ids_.empty() || k == 0) {
        return {};
    }

    const uint32_t rerank_k = std::max(k, k * std::max(1U, rerank_factor));
    const uint32_t ef_eff = std::max<uint32_t>({ef == 0 ? config_.ef_search : ef, rerank_k, 1U});

    uint32_t curr = entry_point_;
    for (int lvl = static_cast<int>(max_level_); lvl >= 1; --lvl) {
        curr = greedy_search_layer(query, curr, static_cast<uint32_t>(lvl));
    }

    std::vector<float> lut;
    pq_.compute_distance_table(config_.metric, query, lut);
    const float q_norm = std::sqrt(std::max(1e-24f, simd::norm_squared(query)));
    const uint32_t m_pq = pq_.num_subspaces();

    auto pq_dist = [&](uint32_t id) noexcept {
        return pq_.adc_distance(
            config_.metric,
            lut,
            q_norm,
            std::span<const uint8_t>(pq_codes_.data() + static_cast<std::size_t>(id) * m_pq, m_pq));
    };

    auto visited = visited_pool_.acquire();
    visited->try_visit(curr);

    const float entry_dist = pq_dist(curr);
    std::priority_queue<Candidate, std::vector<Candidate>, MinDistCmp> cand_q;
    std::priority_queue<Candidate, std::vector<Candidate>, MaxDistCmp> top_q;
    cand_q.push({entry_dist, curr});
    top_q.push({entry_dist, curr});

    while (!cand_q.empty()) {
        const Candidate top_cand = cand_q.top();
        cand_q.pop();
        if (top_cand.dist > top_q.top().dist && top_q.size() >= ef_eff) {
            break;
        }
        const auto& nbrs = l0_links_[top_cand.id];
        for (std::size_t idx = 0; idx < nbrs.size(); ++idx) {
            if (idx + 1 < nbrs.size()) {
                simd::prefetch_l1(
                    pq_codes_.data() + static_cast<std::size_t>(nbrs[idx + 1]) * m_pq);
            }
            const uint32_t nbr = nbrs[idx];
            if (!visited->try_visit(nbr)) {
                continue;
            }
            const float d = pq_dist(nbr);
            if (top_q.size() < ef_eff || d < top_q.top().dist) {
                cand_q.push({d, nbr});
                top_q.push({d, nbr});
                if (top_q.size() > ef_eff) {
                    top_q.pop();
                }
            }
        }
    }
    visited_pool_.release(std::move(visited));

    std::vector<Candidate> approx;
    approx.reserve(top_q.size());
    while (!top_q.empty()) {
        approx.push_back(top_q.top());
        top_q.pop();
    }
    std::sort(approx.begin(), approx.end(), [](const Candidate& a, const Candidate& b) {
        return a.dist < b.dist;
    });

    const std::size_t to_rescore = std::min<std::size_t>(approx.size(), rerank_k);
    std::vector<SearchResult> rescored;
    rescored.reserve(to_rescore);
    for (std::size_t i = 0; i < to_rescore; ++i) {
        const uint32_t id = approx[i].id;
        rescored.push_back({ext_ids_[id], id, query_distance(query, id)});
    }
    std::sort(rescored.begin(), rescored.end(), [](const SearchResult& a, const SearchResult& b) {
        return a.distance < b.distance;
    });
    if (rescored.size() > k) {
        rescored.resize(k);
    }
    return rescored;
}

std::vector<SearchResult> HNSWIndex::search_brute_force(
    std::span<const float> query, uint32_t k) const {
    if (query.size() != config_.dim) {
        throw std::invalid_argument("search_brute_force query dimension mismatch");
    }
    if (ext_ids_.empty() || k == 0) {
        return {};
    }
    std::vector<SearchResult> all;
    all.reserve(ext_ids_.size());
    for (uint32_t i = 0; i < size(); ++i) {
        all.push_back({ext_ids_[i], i, query_distance(query, i)});
    }
    const std::size_t out_n = std::min<std::size_t>(k, all.size());
    std::partial_sort(
        all.begin(),
        all.begin() + static_cast<std::ptrdiff_t>(out_n),
        all.end(),
        [](const SearchResult& a, const SearchResult& b) { return a.distance < b.distance; });
    all.resize(out_n);
    return all;
}

void HNSWIndex::save(const std::string& path) const {
    const std::size_t n = ext_ids_.size();
    const uint32_t l0_stride = 1U + max_m0_;
    const uint32_t upper_stride = 1U + max_m_;

    std::vector<uint32_t> l0_flat(n * l0_stride, 0U);
    for (std::size_t i = 0; i < n; ++i) {
        const auto& nbrs = l0_links_[i];
        const uint32_t deg = static_cast<uint32_t>(std::min<std::size_t>(nbrs.size(), max_m0_));
        l0_flat[i * l0_stride] = deg;
        std::copy_n(nbrs.begin(), deg, l0_flat.data() + i * l0_stride + 1);
    }

    std::vector<uint64_t> upper_offsets(n + 1, 0ULL);
    uint64_t total_upper_u32 = 0;
    for (std::size_t i = 0; i < n; ++i) {
        upper_offsets[i] = total_upper_u32;
        total_upper_u32 += static_cast<uint64_t>(levels_[i]) * upper_stride;
    }
    upper_offsets[n] = total_upper_u32;

    std::vector<uint32_t> upper_flat(total_upper_u32, 0U);
    for (std::size_t i = 0; i < n; ++i) {
        const uint64_t base = upper_offsets[i];
        for (uint32_t lvl = 0; lvl < levels_[i]; ++lvl) {
            const auto& nbrs = upper_links_[i][lvl];
            const uint32_t deg = static_cast<uint32_t>(std::min<std::size_t>(nbrs.size(), max_m_));
            const uint64_t slot = base + static_cast<uint64_t>(lvl) * upper_stride;
            upper_flat[slot] = deg;
            std::copy_n(nbrs.begin(), deg, upper_flat.data() + slot + 1);
        }
    }

    SerializedIndexPayload payload;
    payload.metric = config_.metric;
    payload.has_pq = has_pq_;
    payload.dim = config_.dim;
    payload.num_vectors = n;
    payload.m_hnsw = max_m_;
    payload.ef_construction = config_.ef_construction;
    payload.max_level = max_level_;
    payload.entry_point = entry_point_;
    payload.pq_subspaces = has_pq_ ? pq_.num_subspaces() : config_.pq_subspaces;
    payload.pq_active_centroids = has_pq_ ? pq_.active_centroids() : 0U;

    payload.vectors = vectors_;
    if (has_pq_) {
        payload.pq_centroids = pq_.centroids();
        payload.pq_norm_sq = pq_.centroid_norm_sq();
        payload.pq_codes = pq_codes_;
    }
    payload.levels = levels_;
    payload.l0_links_flat = l0_flat;
    payload.upper_offsets = upper_offsets;
    payload.upper_links_flat = upper_flat;
    payload.ext_ids = ext_ids_;

    write_vdb_file(path, payload);
}

MMapHNSWIndex MMapHNSWIndex::open(const std::string& path) {
    MMapHNSWIndex idx;
    idx.region_ = MMapRegion::open_readonly(path);
    idx.header_ = validate_vdb_region(idx.region_);

    idx.l0_stride_ = 1U + 2U * idx.header_.m_hnsw;
    idx.upper_stride_ = 1U + idx.header_.m_hnsw;

    idx.vectors_ = idx.region_.ptr_at<float>(idx.header_.vectors_offset);
    idx.levels_ = idx.region_.ptr_at<uint32_t>(idx.header_.levels_offset);
    idx.l0_links_ = idx.region_.ptr_at<uint32_t>(idx.header_.l0_links_offset);
    idx.upper_offsets_ = idx.region_.ptr_at<uint64_t>(idx.header_.upper_offsets_offset);
    idx.upper_links_ = idx.region_.ptr_at<uint32_t>(idx.header_.upper_links_offset);
    idx.ext_ids_ = idx.region_.ptr_at<uint64_t>(idx.header_.ext_ids_offset);

    if ((idx.header_.flags & 1U) != 0U && idx.header_.num_vectors > 0) {
        const uint32_t m_pq = idx.header_.pq_subspaces;
        const uint32_t ds = static_cast<uint32_t>(idx.header_.dim) / m_pq;
        const std::size_t centroids_len =
            static_cast<std::size_t>(m_pq) * ProductQuantizer::kCodebookStride * ds;
        const std::size_t norm_sq_len =
            static_cast<std::size_t>(m_pq) * ProductQuantizer::kCodebookStride;

        idx.pq_ = ProductQuantizer::from_buffers(
            static_cast<uint32_t>(idx.header_.dim),
            m_pq,
            idx.header_.pq_active_centroids,
            std::span<const float>(
                idx.region_.ptr_at<float>(idx.header_.pq_centroids_offset), centroids_len),
            std::span<const float>(
                idx.region_.ptr_at<float>(idx.header_.pq_norm_sq_offset), norm_sq_len));
        idx.pq_codes_ = idx.region_.ptr_at<uint8_t>(idx.header_.pq_codes_offset);
    }

    idx.visited_pool_.resize(static_cast<uint32_t>(idx.header_.num_vectors));
    return idx;
}

double MMapHNSWIndex::pq_compression_ratio() const noexcept {
    if (!has_pq() || header_.pq_subspaces == 0) {
        return 1.0;
    }
    return static_cast<double>(header_.dim * sizeof(float)) /
           static_cast<double>(header_.pq_subspaces * sizeof(uint8_t));
}

std::span<const float> MMapHNSWIndex::vector_at(uint32_t internal_id) const noexcept {
    return std::span<const float>(
        vectors_ + static_cast<std::size_t>(internal_id) * header_.dim, header_.dim);
}

std::span<const uint32_t> MMapHNSWIndex::get_neighbors(uint32_t id, uint32_t level) const noexcept {
    if (level == 0) {
        const uint32_t* slot = l0_links_ + static_cast<std::size_t>(id) * l0_stride_;
        return std::span<const uint32_t>(slot + 1, slot[0]);
    }
    const uint64_t slot_idx =
        upper_offsets_[id] + static_cast<uint64_t>(level - 1) * upper_stride_;
    const uint32_t* slot = upper_links_ + slot_idx;
    return std::span<const uint32_t>(slot + 1, slot[0]);
}

float MMapHNSWIndex::query_fp32_dist(std::span<const float> query, uint32_t id) const noexcept {
    return simd::distance(metric(), query, vector_at(id));
}

uint32_t MMapHNSWIndex::greedy_search_layer(
    std::span<const float> query, uint32_t entry, uint32_t level) const {
    uint32_t curr = entry;
    float curr_dist = query_fp32_dist(query, curr);
    bool improved = true;
    while (improved) {
        improved = false;
        const auto nbrs = get_neighbors(curr, level);
        for (uint32_t nbr : nbrs) {
            const float d = query_fp32_dist(query, nbr);
            if (d < curr_dist) {
                curr_dist = d;
                curr = nbr;
                improved = true;
            }
        }
    }
    return curr;
}

std::vector<SearchResult> MMapHNSWIndex::search_exact(
    std::span<const float> query, uint32_t k, uint32_t ef) const {
    if (query.size() != header_.dim) {
        throw std::invalid_argument("MMapHNSWIndex::search_exact query dimension mismatch");
    }
    if (header_.num_vectors == 0 || k == 0) {
        return {};
    }

    const uint32_t ef_eff = std::max<uint32_t>({ef, k, 1U});
    uint32_t curr = header_.entry_point;
    for (int lvl = static_cast<int>(header_.max_level); lvl >= 1; --lvl) {
        curr = greedy_search_layer(query, curr, static_cast<uint32_t>(lvl));
    }

    struct Cand {
        float dist;
        uint32_t id;
    };

    auto visited = visited_pool_.acquire();
    visited->try_visit(curr);

    const float entry_dist = query_fp32_dist(query, curr);
    std::priority_queue<Cand, std::vector<Cand>, MinDistCmp> cand_q;
    std::priority_queue<Cand, std::vector<Cand>, MaxDistCmp> top_q;
    cand_q.push({entry_dist, curr});
    top_q.push({entry_dist, curr});

    while (!cand_q.empty()) {
        const Cand top_cand = cand_q.top();
        cand_q.pop();
        if (top_cand.dist > top_q.top().dist && top_q.size() >= ef_eff) {
            break;
        }
        const auto nbrs = get_neighbors(top_cand.id, 0);
        for (std::size_t idx = 0; idx < nbrs.size(); ++idx) {
            if (idx + 1 < nbrs.size()) {
                simd::prefetch_l1(vectors_ + static_cast<std::size_t>(nbrs[idx + 1]) * header_.dim);
            }
            const uint32_t nbr = nbrs[idx];
            if (!visited->try_visit(nbr)) {
                continue;
            }
            const float d = query_fp32_dist(query, nbr);
            if (top_q.size() < ef_eff || d < top_q.top().dist) {
                cand_q.push({d, nbr});
                top_q.push({d, nbr});
                if (top_q.size() > ef_eff) {
                    top_q.pop();
                }
            }
        }
    }
    visited_pool_.release(std::move(visited));

    std::vector<SearchResult> results;
    results.reserve(top_q.size());
    while (!top_q.empty()) {
        const uint32_t id = top_q.top().id;
        results.push_back({ext_ids_[id], id, top_q.top().dist});
        top_q.pop();
    }
    std::sort(results.begin(), results.end(), [](const SearchResult& a, const SearchResult& b) {
        return a.distance < b.distance;
    });
    if (results.size() > k) {
        results.resize(k);
    }
    return results;
}

std::vector<SearchResult> MMapHNSWIndex::search_pq8(
    std::span<const float> query,
    uint32_t k,
    uint32_t ef,
    uint32_t rerank_factor) const {
    if (query.size() != header_.dim) {
        throw std::invalid_argument("MMapHNSWIndex::search_pq8 query dimension mismatch");
    }
    if (!has_pq()) {
        throw std::runtime_error("MMapHNSWIndex was saved without PQ8 codes");
    }
    if (header_.num_vectors == 0 || k == 0) {
        return {};
    }

    const uint32_t rerank_k = std::max(k, k * std::max(1U, rerank_factor));
    const uint32_t ef_eff = std::max<uint32_t>({ef, rerank_k, 1U});

    uint32_t curr = header_.entry_point;
    for (int lvl = static_cast<int>(header_.max_level); lvl >= 1; --lvl) {
        curr = greedy_search_layer(query, curr, static_cast<uint32_t>(lvl));
    }

    std::vector<float> lut;
    pq_.compute_distance_table(metric(), query, lut);
    const float q_norm = std::sqrt(std::max(1e-24f, simd::norm_squared(query)));
    const uint32_t m_pq = pq_.num_subspaces();

    auto pq_dist = [&](uint32_t id) noexcept {
        return pq_.adc_distance(
            metric(),
            lut,
            q_norm,
            std::span<const uint8_t>(pq_codes_ + static_cast<std::size_t>(id) * m_pq, m_pq));
    };

    struct Cand {
        float dist;
        uint32_t id;
    };

    auto visited = visited_pool_.acquire();
    visited->try_visit(curr);

    const float entry_dist = pq_dist(curr);
    std::priority_queue<Cand, std::vector<Cand>, MinDistCmp> cand_q;
    std::priority_queue<Cand, std::vector<Cand>, MaxDistCmp> top_q;
    cand_q.push({entry_dist, curr});
    top_q.push({entry_dist, curr});

    while (!cand_q.empty()) {
        const Cand top_cand = cand_q.top();
        cand_q.pop();
        if (top_cand.dist > top_q.top().dist && top_q.size() >= ef_eff) {
            break;
        }
        const auto nbrs = get_neighbors(top_cand.id, 0);
        for (std::size_t idx = 0; idx < nbrs.size(); ++idx) {
            if (idx + 1 < nbrs.size()) {
                simd::prefetch_l1(pq_codes_ + static_cast<std::size_t>(nbrs[idx + 1]) * m_pq);
            }
            const uint32_t nbr = nbrs[idx];
            if (!visited->try_visit(nbr)) {
                continue;
            }
            const float d = pq_dist(nbr);
            if (top_q.size() < ef_eff || d < top_q.top().dist) {
                cand_q.push({d, nbr});
                top_q.push({d, nbr});
                if (top_q.size() > ef_eff) {
                    top_q.pop();
                }
            }
        }
    }
    visited_pool_.release(std::move(visited));

    std::vector<Cand> approx;
    approx.reserve(top_q.size());
    while (!top_q.empty()) {
        approx.push_back(top_q.top());
        top_q.pop();
    }
    std::sort(approx.begin(), approx.end(), [](const Cand& a, const Cand& b) {
        return a.dist < b.dist;
    });

    const std::size_t to_rescore = std::min<std::size_t>(approx.size(), rerank_k);
    std::vector<SearchResult> rescored;
    rescored.reserve(to_rescore);
    for (std::size_t i = 0; i < to_rescore; ++i) {
        const uint32_t id = approx[i].id;
        rescored.push_back({ext_ids_[id], id, query_fp32_dist(query, id)});
    }
    std::sort(rescored.begin(), rescored.end(), [](const SearchResult& a, const SearchResult& b) {
        return a.distance < b.distance;
    });
    if (rescored.size() > k) {
        rescored.resize(k);
    }
    return rescored;
}

std::vector<SearchResult> MMapHNSWIndex::search_brute_force(
    std::span<const float> query, uint32_t k) const {
    if (query.size() != header_.dim) {
        throw std::invalid_argument("MMapHNSWIndex::search_brute_force query dimension mismatch");
    }
    if (header_.num_vectors == 0 || k == 0) {
        return {};
    }
    std::vector<SearchResult> all;
    all.reserve(header_.num_vectors);
    for (uint32_t i = 0; i < static_cast<uint32_t>(header_.num_vectors); ++i) {
        all.push_back({ext_ids_[i], i, query_fp32_dist(query, i)});
    }
    const std::size_t out_n = std::min<std::size_t>(k, all.size());
    std::partial_sort(
        all.begin(),
        all.begin() + static_cast<std::ptrdiff_t>(out_n),
        all.end(),
        [](const SearchResult& a, const SearchResult& b) { return a.distance < b.distance; });
    all.resize(out_n);
    return all;
}

}  // namespace vectordb
