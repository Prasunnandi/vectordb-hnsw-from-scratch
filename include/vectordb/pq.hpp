#pragma once

#include <cstdint>
#include <span>
#include <vector>

#include "vectordb/simd_distance.hpp"

namespace vectordb {

struct PQStats {
    double reconstruction_mse = 0.0;
    double sqnr_db = 0.0;
    double compression_ratio = 1.0;
    uint32_t active_centroids = 0;
};

class ProductQuantizer {
public:
    static constexpr uint32_t kCodebookStride = 256;

    ProductQuantizer() = default;
    ProductQuantizer(uint32_t dim, uint32_t num_subspaces, uint32_t max_centroids = 256);

    static ProductQuantizer from_buffers(
        uint32_t dim,
        uint32_t num_subspaces,
        uint32_t active_centroids,
        std::span<const float> centroids,
        std::span<const float> centroid_norm_sq);

    void train(
        std::span<const float> flat_vectors,
        uint32_t num_vectors,
        uint32_t max_iters = 25,
        uint64_t seed = 42);

    void encode(std::span<const float> vec, std::span<uint8_t> out_code) const;
    std::vector<uint8_t> encode_batch(
        std::span<const float> flat_vectors, uint32_t num_vectors) const;

    void decode(std::span<const uint8_t> code, std::span<float> out_vec) const;
    std::vector<float> decode(std::span<const uint8_t> code) const;

    void compute_distance_table(
        simd::Metric metric,
        std::span<const float> query,
        std::vector<float>& out_lut) const;

    float adc_distance(
        simd::Metric metric,
        std::span<const float> lut,
        float query_norm,
        std::span<const uint8_t> code) const noexcept;

    PQStats evaluate(
        std::span<const float> flat_vectors,
        uint32_t num_vectors,
        std::span<const uint8_t> codes) const;

    uint32_t dim() const noexcept { return dim_; }
    uint32_t num_subspaces() const noexcept { return num_subspaces_; }
    uint32_t subspace_dim() const noexcept { return subspace_dim_; }
    uint32_t max_centroids() const noexcept { return max_centroids_; }
    uint32_t active_centroids() const noexcept { return active_centroids_; }
    bool is_trained() const noexcept { return trained_; }

    std::span<const float> centroids() const noexcept { return centroids_; }
    std::span<const float> centroid_norm_sq() const noexcept { return centroid_norm_sq_; }

private:
    uint32_t dim_ = 0;
    uint32_t num_subspaces_ = 0;
    uint32_t subspace_dim_ = 0;
    uint32_t max_centroids_ = 256;
    uint32_t active_centroids_ = 0;
    bool trained_ = false;

    // Layout: [subspace m][centroid k in 0..255][subspace_dim d]
    std::vector<float> centroids_;
    // Layout: [subspace m][centroid k in 0..255] storing ||C_{m,k}||_2^2
    std::vector<float> centroid_norm_sq_;

    void refresh_norm_sq();
};

}  // namespace vectordb
