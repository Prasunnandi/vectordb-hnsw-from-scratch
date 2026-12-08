#pragma once

#include <cstddef>
#include <cstdint>
#include <span>
#include <string>

#include "vectordb/simd_distance.hpp"

namespace vectordb {

struct VDBHeader {
    char magic[4];                  // "VDB1"
    uint32_t version;               // 1
    uint32_t metric;                // simd::Metric
    uint32_t flags;                 // bit 0: has_pq
    uint64_t dim;                   // Vector dimension D
    uint64_t num_vectors;           // Number of indexed vectors N
    uint32_t m_hnsw;                // HNSW M parameter
    uint32_t ef_construction;       // HNSW ef_construction
    uint32_t max_level;             // Max graph level
    uint32_t entry_point;           // Entry point internal node ID (UINT32_MAX if empty)
    uint32_t pq_subspaces;          // M_pq
    uint32_t pq_active_centroids;   // Active centroids per subspace (<= 256)
    uint64_t vectors_offset;        // 64B-aligned byte offset to float[N * D]
    uint64_t pq_centroids_offset;   // 64B-aligned byte offset to float[M_pq * 256 * d_s]
    uint64_t pq_norm_sq_offset;     // 64B-aligned byte offset to float[M_pq * 256]
    uint64_t pq_codes_offset;       // 64B-aligned byte offset to uint8_t[N * M_pq]
    uint64_t levels_offset;         // 64B-aligned byte offset to uint32_t[N]
    uint64_t l0_links_offset;       // 64B-aligned byte offset to uint32_t[N * (1 + 2 * M)]
    uint64_t upper_offsets_offset;  // 64B-aligned byte offset to uint64_t[N + 1]
    uint64_t upper_links_offset;    // 64B-aligned byte offset to upper layer fixed slots
    uint64_t ext_ids_offset;        // 64B-aligned byte offset to uint64_t[N]
    uint64_t total_file_bytes;      // Total valid file size in bytes
    uint32_t header_crc32;          // IEEE CRC32 over bytes [0 .. 136)
    uint32_t reserved;              // Zero padding
};

static_assert(sizeof(VDBHeader) == 144, "VDBHeader size mismatch");
static_assert(offsetof(VDBHeader, header_crc32) == 136, "VDBHeader CRC offset mismatch");

uint32_t crc32_ieee(const uint8_t* data, std::size_t length) noexcept;

class MMapRegion {
public:
    MMapRegion() = default;
    ~MMapRegion();

    MMapRegion(const MMapRegion&) = delete;
    MMapRegion& operator=(const MMapRegion&) = delete;
    MMapRegion(MMapRegion&& other) noexcept;
    MMapRegion& operator=(MMapRegion&& other) noexcept;

    static MMapRegion open_readonly(const std::string& path);

    void close() noexcept;

    const uint8_t* data() const noexcept { return data_; }
    std::size_t size() const noexcept { return size_; }
    bool is_open() const noexcept { return data_ != nullptr; }

    template <typename T>
    const T* ptr_at(uint64_t byte_offset) const noexcept {
        return reinterpret_cast<const T*>(data_ + byte_offset);
    }

private:
    const uint8_t* data_ = nullptr;
    std::size_t size_ = 0;

#ifdef _WIN32
    void* file_handle_ = nullptr;
    void* mapping_handle_ = nullptr;
#else
    int fd_ = -1;
#endif
};

struct SerializedIndexPayload {
    simd::Metric metric = simd::Metric::L2;
    bool has_pq = false;
    uint64_t dim = 0;
    uint64_t num_vectors = 0;
    uint32_t m_hnsw = 16;
    uint32_t ef_construction = 128;
    uint32_t max_level = 0;
    uint32_t entry_point = UINT32_MAX;
    uint32_t pq_subspaces = 0;
    uint32_t pq_active_centroids = 0;

    std::span<const float> vectors;
    std::span<const float> pq_centroids;
    std::span<const float> pq_norm_sq;
    std::span<const uint8_t> pq_codes;
    std::span<const uint32_t> levels;
    std::span<const uint32_t> l0_links_flat;
    std::span<const uint64_t> upper_offsets;
    std::span<const uint32_t> upper_links_flat;
    std::span<const uint64_t> ext_ids;
};

void write_vdb_file(const std::string& path, const SerializedIndexPayload& payload);
const VDBHeader& validate_vdb_region(const MMapRegion& region);

}  // namespace vectordb
