#include "vectordb/pq.hpp"

#include <algorithm>
#include <cmath>
#include <limits>
#include <numeric>
#include <random>
#include <stdexcept>

namespace vectordb {

ProductQuantizer::ProductQuantizer(
    uint32_t dim, uint32_t num_subspaces, uint32_t max_centroids)
    : dim_(dim),
      num_subspaces_(num_subspaces),
      max_centroids_(max_centroids) {
    if (dim_ == 0 || num_subspaces_ == 0) {
        throw std::invalid_argument("dim and num_subspaces must be positive");
    }
    if (dim_ % num_subspaces_ != 0) {
        throw std::invalid_argument("dim must be divisible by num_subspaces");
    }
    if (max_centroids_ == 0 || max_centroids_ > kCodebookStride) {
        throw std::invalid_argument("max_centroids must be in [1, 256]");
    }
    subspace_dim_ = dim_ / num_subspaces_;
}

ProductQuantizer ProductQuantizer::from_buffers(
    uint32_t dim,
    uint32_t num_subspaces,
    uint32_t active_centroids,
    std::span<const float> centroids,
    std::span<const float> centroid_norm_sq) {
    ProductQuantizer pq(dim, num_subspaces, kCodebookStride);
    if (active_centroids == 0 || active_centroids > kCodebookStride) {
        throw std::invalid_argument("invalid active_centroids in from_buffers");
    }
    const std::size_t expected_centroids =
        static_cast<std::size_t>(num_subspaces) * kCodebookStride * pq.subspace_dim_;
    const std::size_t expected_norms =
        static_cast<std::size_t>(num_subspaces) * kCodebookStride;
    if (centroids.size() != expected_centroids || centroid_norm_sq.size() != expected_norms) {
        throw std::invalid_argument("centroid buffer size mismatch in from_buffers");
    }
    pq.active_centroids_ = active_centroids;
    pq.centroids_.assign(centroids.begin(), centroids.end());
    pq.centroid_norm_sq_.assign(centroid_norm_sq.begin(), centroid_norm_sq.end());
    pq.trained_ = true;
    return pq;
}

void ProductQuantizer::refresh_norm_sq() {
    centroid_norm_sq_.assign(
        static_cast<std::size_t>(num_subspaces_) * kCodebookStride, 0.0f);
    for (uint32_t m = 0; m < num_subspaces_; ++m) {
        for (uint32_t k = 0; k < active_centroids_; ++k) {
            const float* c = centroids_.data() +
                (static_cast<std::size_t>(m) * kCodebookStride + k) * subspace_dim_;
            centroid_norm_sq_[static_cast<std::size_t>(m) * kCodebookStride + k] =
                simd::norm_squared(std::span<const float>(c, subspace_dim_));
        }
    }
}

void ProductQuantizer::train(
    std::span<const float> flat_vectors,
    uint32_t num_vectors,
    uint32_t max_iters,
    uint64_t seed) {
    if (num_vectors == 0) {
        throw std::invalid_argument("cannot train PQ on empty dataset");
    }
    if (flat_vectors.size() != static_cast<std::size_t>(num_vectors) * dim_) {
        throw std::invalid_argument("flat_vectors size does not match num_vectors * dim");
    }

    active_centroids_ = (num_vectors >= max_centroids_)
        ? max_centroids_
        : (num_vectors >= 16U ? std::max(4U, num_vectors / 4U) : num_vectors);
    centroids_.assign(
        static_cast<std::size_t>(num_subspaces_) * kCodebookStride * subspace_dim_, 0.0f);

    std::vector<float> subvecs(static_cast<std::size_t>(num_vectors) * subspace_dim_);
    std::vector<float> min_dist_sq(num_vectors);
    std::vector<uint32_t> assignments(num_vectors);
    std::vector<float> sums(static_cast<std::size_t>(active_centroids_) * subspace_dim_);
    std::vector<uint32_t> counts(active_centroids_);

    for (uint32_t m = 0; m < num_subspaces_; ++m) {
        const std::size_t col_offset = static_cast<std::size_t>(m) * subspace_dim_;
        for (uint32_t i = 0; i < num_vectors; ++i) {
            const float* src = flat_vectors.data() + static_cast<std::size_t>(i) * dim_ + col_offset;
            float* dst = subvecs.data() + static_cast<std::size_t>(i) * subspace_dim_;
            std::copy(src, src + subspace_dim_, dst);
        }

        float* c_base =
            centroids_.data() + static_cast<std::size_t>(m) * kCodebookStride * subspace_dim_;
        std::mt19937_64 rng(seed ^ (static_cast<uint64_t>(m + 1) * 0x9E3779B97F4A7C15ULL));

        // K-Means++ initialization
        const uint32_t first_idx = static_cast<uint32_t>(rng() % num_vectors);
        std::copy_n(
            subvecs.data() + static_cast<std::size_t>(first_idx) * subspace_dim_,
            subspace_dim_,
            c_base);

        for (uint32_t i = 0; i < num_vectors; ++i) {
            min_dist_sq[i] = simd::l2_squared(
                std::span<const float>(subvecs.data() + static_cast<std::size_t>(i) * subspace_dim_, subspace_dim_),
                std::span<const float>(c_base, subspace_dim_));
        }

        for (uint32_t k = 1; k < active_centroids_; ++k) {
            double total_weight = 0.0;
            for (uint32_t i = 0; i < num_vectors; ++i) {
                total_weight += static_cast<double>(std::max(0.0f, min_dist_sq[i]));
            }

            uint32_t chosen = 0;
            if (total_weight <= 1e-18) {
                chosen = k % num_vectors;
            } else {
                std::uniform_real_distribution<double> dist(0.0, total_weight);
                double target = dist(rng);
                double accum = 0.0;
                chosen = num_vectors - 1;
                for (uint32_t i = 0; i < num_vectors; ++i) {
                    accum += static_cast<double>(std::max(0.0f, min_dist_sq[i]));
                    if (accum >= target) {
                        chosen = i;
                        break;
                    }
                }
            }

            float* ck = c_base + static_cast<std::size_t>(k) * subspace_dim_;
            std::copy_n(
                subvecs.data() + static_cast<std::size_t>(chosen) * subspace_dim_,
                subspace_dim_,
                ck);

            const std::span<const float> ck_span(ck, subspace_dim_);
            for (uint32_t i = 0; i < num_vectors; ++i) {
                const float d = simd::l2_squared(
                    std::span<const float>(
                        subvecs.data() + static_cast<std::size_t>(i) * subspace_dim_, subspace_dim_),
                    ck_span);
                if (d < min_dist_sq[i]) {
                    min_dist_sq[i] = d;
                }
            }
        }

        // Lloyd's refinement with empty-cluster splitting
        double prev_inertia = std::numeric_limits<double>::max();
        for (uint32_t iter = 0; iter < max_iters; ++iter) {
            std::fill(sums.begin(), sums.end(), 0.0f);
            std::fill(counts.begin(), counts.end(), 0U);
            double inertia = 0.0;

            for (uint32_t i = 0; i < num_vectors; ++i) {
                const std::span<const float> x(
                    subvecs.data() + static_cast<std::size_t>(i) * subspace_dim_, subspace_dim_);
                float best_dist = std::numeric_limits<float>::max();
                uint32_t best_k = 0;
                for (uint32_t k = 0; k < active_centroids_; ++k) {
                    const float d = simd::l2_squared(
                        x,
                        std::span<const float>(
                            c_base + static_cast<std::size_t>(k) * subspace_dim_, subspace_dim_));
                    if (d < best_dist) {
                        best_dist = d;
                        best_k = k;
                    }
                }
                assignments[i] = best_k;
                inertia += static_cast<double>(best_dist);
                ++counts[best_k];
                float* sum_k = sums.data() + static_cast<std::size_t>(best_k) * subspace_dim_;
                for (uint32_t d = 0; d < subspace_dim_; ++d) {
                    sum_k[d] += x[d];
                }
            }

            for (uint32_t k = 0; k < active_centroids_; ++k) {
                if (counts[k] > 0) {
                    const float inv = 1.0f / static_cast<float>(counts[k]);
                    const float* sum_k = sums.data() + static_cast<std::size_t>(k) * subspace_dim_;
                    float* ck = c_base + static_cast<std::size_t>(k) * subspace_dim_;
                    for (uint32_t d = 0; d < subspace_dim_; ++d) {
                        ck[d] = sum_k[d] * inv;
                    }
                }
            }

            // Split largest populated cluster into any empty cluster
            for (uint32_t k = 0; k < active_centroids_; ++k) {
                if (counts[k] == 0) {
                    uint32_t donor = 0;
                    for (uint32_t c = 1; c < active_centroids_; ++c) {
                        if (counts[c] > counts[donor]) {
                            donor = c;
                        }
                    }
                    if (counts[donor] >= 2) {
                        float* cd = c_base + static_cast<std::size_t>(donor) * subspace_dim_;
                        float* ck = c_base + static_cast<std::size_t>(k) * subspace_dim_;
                        const uint32_t split_dim = k % subspace_dim_;
                        const float eps = 1e-4f * (std::abs(cd[split_dim]) + 1.0f);
                        std::copy_n(cd, subspace_dim_, ck);
                        ck[split_dim] += eps;
                        cd[split_dim] -= eps;
                        counts[k] = counts[donor] / 2;
                        counts[donor] -= counts[k];
                    }
                }
            }

            const double rel_change =
                std::abs(prev_inertia - inertia) / (prev_inertia + 1e-12);
            if (iter > 0 && rel_change < 1e-6) {
                break;
            }
            prev_inertia = inertia;
        }
    }

    refresh_norm_sq();
    trained_ = true;
}

void ProductQuantizer::encode(std::span<const float> vec, std::span<uint8_t> out_code) const {
    if (!trained_) {
        throw std::runtime_error("ProductQuantizer must be trained before encode");
    }
    if (vec.size() != dim_ || out_code.size() != num_subspaces_) {
        throw std::invalid_argument("encode dimension mismatch");
    }

    for (uint32_t m = 0; m < num_subspaces_; ++m) {
        const std::span<const float> subvec =
            vec.subspan(static_cast<std::size_t>(m) * subspace_dim_, subspace_dim_);
        const float* c_base =
            centroids_.data() + static_cast<std::size_t>(m) * kCodebookStride * subspace_dim_;

        float best_dist = std::numeric_limits<float>::max();
        uint32_t best_k = 0;
        for (uint32_t k = 0; k < active_centroids_; ++k) {
            const float d = simd::l2_squared(
                subvec,
                std::span<const float>(
                    c_base + static_cast<std::size_t>(k) * subspace_dim_, subspace_dim_));
            if (d < best_dist) {
                best_dist = d;
                best_k = k;
            }
        }
        out_code[m] = static_cast<uint8_t>(best_k);
    }
}

std::vector<uint8_t> ProductQuantizer::encode_batch(
    std::span<const float> flat_vectors, uint32_t num_vectors) const {
    if (flat_vectors.size() != static_cast<std::size_t>(num_vectors) * dim_) {
        throw std::invalid_argument("encode_batch input size mismatch");
    }
    std::vector<uint8_t> codes(static_cast<std::size_t>(num_vectors) * num_subspaces_);
    for (uint32_t i = 0; i < num_vectors; ++i) {
        encode(
            flat_vectors.subspan(static_cast<std::size_t>(i) * dim_, dim_),
            std::span<uint8_t>(
                codes.data() + static_cast<std::size_t>(i) * num_subspaces_, num_subspaces_));
    }
    return codes;
}

void ProductQuantizer::decode(std::span<const uint8_t> code, std::span<float> out_vec) const {
    if (!trained_) {
        throw std::runtime_error("ProductQuantizer must be trained before decode");
    }
    if (code.size() != num_subspaces_ || out_vec.size() != dim_) {
        throw std::invalid_argument("decode size mismatch");
    }
    for (uint32_t m = 0; m < num_subspaces_; ++m) {
        const uint32_t k = code[m];
        if (k >= active_centroids_) {
            throw std::out_of_range("PQ code exceeds active_centroids");
        }
        const float* src = centroids_.data() +
            (static_cast<std::size_t>(m) * kCodebookStride + k) * subspace_dim_;
        std::copy_n(
            src, subspace_dim_, out_vec.data() + static_cast<std::size_t>(m) * subspace_dim_);
    }
}

std::vector<float> ProductQuantizer::decode(std::span<const uint8_t> code) const {
    std::vector<float> out(dim_);
    decode(code, out);
    return out;
}

void ProductQuantizer::compute_distance_table(
    simd::Metric metric,
    std::span<const float> query,
    std::vector<float>& out_lut) const {
    if (!trained_) {
        throw std::runtime_error("ProductQuantizer must be trained before compute_distance_table");
    }
    if (query.size() != dim_) {
        throw std::invalid_argument("query dimension mismatch");
    }

    out_lut.assign(static_cast<std::size_t>(num_subspaces_) * kCodebookStride, 0.0f);
    for (uint32_t m = 0; m < num_subspaces_; ++m) {
        const std::span<const float> q_sub =
            query.subspan(static_cast<std::size_t>(m) * subspace_dim_, subspace_dim_);
        const float* c_base =
            centroids_.data() + static_cast<std::size_t>(m) * kCodebookStride * subspace_dim_;
        float* lut_m = out_lut.data() + static_cast<std::size_t>(m) * kCodebookStride;

        for (uint32_t k = 0; k < active_centroids_; ++k) {
            const std::span<const float> c_sub(
                c_base + static_cast<std::size_t>(k) * subspace_dim_, subspace_dim_);
            if (metric == simd::Metric::L2) {
                lut_m[k] = simd::l2_squared(q_sub, c_sub);
            } else if (metric == simd::Metric::InnerProduct) {
                lut_m[k] = -simd::inner_product(q_sub, c_sub);
            } else {
                lut_m[k] = simd::inner_product(q_sub, c_sub);
            }
        }
    }
}

float ProductQuantizer::adc_distance(
    simd::Metric metric,
    std::span<const float> lut,
    float query_norm,
    std::span<const uint8_t> code) const noexcept {
    if (metric != simd::Metric::Cosine) {
        return simd::adc_lut_accumulate(lut.data(), code.data(), num_subspaces_, kCodebookStride);
    }
    const float dot =
        simd::adc_lut_accumulate(lut.data(), code.data(), num_subspaces_, kCodebookStride);
    const float hat_norm_sq = simd::adc_lut_accumulate(
        centroid_norm_sq_.data(), code.data(), num_subspaces_, kCodebookStride);
    const float denom = std::sqrt(std::max(1e-24f, query_norm * query_norm * hat_norm_sq));
    const float cos_sim = std::clamp(dot / denom, -1.0f, 1.0f);
    return 1.0f - cos_sim;
}

PQStats ProductQuantizer::evaluate(
    std::span<const float> flat_vectors,
    uint32_t num_vectors,
    std::span<const uint8_t> codes) const {
    if (num_vectors == 0 ||
        flat_vectors.size() != static_cast<std::size_t>(num_vectors) * dim_ ||
        codes.size() != static_cast<std::size_t>(num_vectors) * num_subspaces_) {
        throw std::invalid_argument("invalid inputs to ProductQuantizer::evaluate");
    }

    double total_sq_err = 0.0;
    double total_signal_power = 0.0;
    std::vector<float> recon(dim_);

    for (uint32_t i = 0; i < num_vectors; ++i) {
        const std::span<const float> orig =
            flat_vectors.subspan(static_cast<std::size_t>(i) * dim_, dim_);
        const std::span<const uint8_t> code =
            codes.subspan(static_cast<std::size_t>(i) * num_subspaces_, num_subspaces_);
        decode(code, recon);

        total_sq_err += static_cast<double>(simd::l2_squared(orig, recon));
        total_signal_power += static_cast<double>(simd::norm_squared(orig));
    }

    PQStats stats;
    stats.active_centroids = active_centroids_;
    stats.reconstruction_mse = total_sq_err / static_cast<double>(static_cast<std::size_t>(num_vectors) * dim_);
    stats.sqnr_db =
        (total_sq_err > 1e-18)
            ? 10.0 * std::log10(std::max(1e-18, total_signal_power) / total_sq_err)
            : 120.0;
    stats.compression_ratio =
        static_cast<double>(dim_ * sizeof(float)) / static_cast<double>(num_subspaces_ * sizeof(uint8_t));
    return stats;
}

}  // namespace vectordb
