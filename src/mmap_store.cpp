#include "vectordb/mmap_store.hpp"

#include <array>
#include <cstring>
#include <fstream>
#include <stdexcept>
#include <utility>

#ifdef _WIN32
#ifndef NOMINMAX
#define NOMINMAX
#endif
#ifndef WIN32_LEAN_AND_MEAN
#define WIN32_LEAN_AND_MEAN
#endif
#include <windows.h>
#else
#include <fcntl.h>
#include <sys/mman.h>
#include <sys/stat.h>
#include <unistd.h>
#endif

namespace vectordb {

namespace {

constexpr uint64_t align64(uint64_t val) noexcept {
    return (val + 63ULL) & ~63ULL;
}

void write_zero_pad(std::ofstream& ofs, uint64_t count) {
    static constexpr std::array<char, 64> zeros{};
    while (count > 0) {
        const std::size_t chunk = static_cast<std::size_t>(std::min<uint64_t>(count, zeros.size()));
        ofs.write(zeros.data(), static_cast<std::streamsize>(chunk));
        count -= chunk;
    }
}

template <typename T>
void write_span(std::ofstream& ofs, std::span<const T> data) {
    if (!data.empty()) {
        ofs.write(
            reinterpret_cast<const char*>(data.data()),
            static_cast<std::streamsize>(data.size_bytes()));
    }
}

}  // namespace

uint32_t crc32_ieee(const uint8_t* data, std::size_t length) noexcept {
    uint32_t crc = 0xFFFFFFFFU;
    for (std::size_t i = 0; i < length; ++i) {
        crc ^= static_cast<uint32_t>(data[i]);
        for (int b = 0; b < 8; ++b) {
            const uint32_t mask = -(crc & 1U);
            crc = (crc >> 1U) ^ (0xEDB88320U & mask);
        }
    }
    return ~crc;
}

MMapRegion::~MMapRegion() {
    close();
}

MMapRegion::MMapRegion(MMapRegion&& other) noexcept
    : data_(other.data_),
      size_(other.size_)
#ifdef _WIN32
      ,
      file_handle_(other.file_handle_),
      mapping_handle_(other.mapping_handle_)
#else
      ,
      fd_(other.fd_)
#endif
{
    other.data_ = nullptr;
    other.size_ = 0;
#ifdef _WIN32
    other.file_handle_ = nullptr;
    other.mapping_handle_ = nullptr;
#else
    other.fd_ = -1;
#endif
}

MMapRegion& MMapRegion::operator=(MMapRegion&& other) noexcept {
    if (this != &other) {
        close();
        data_ = other.data_;
        size_ = other.size_;
        other.data_ = nullptr;
        other.size_ = 0;
#ifdef _WIN32
        file_handle_ = other.file_handle_;
        mapping_handle_ = other.mapping_handle_;
        other.file_handle_ = nullptr;
        other.mapping_handle_ = nullptr;
#else
        fd_ = other.fd_;
        other.fd_ = -1;
#endif
    }
    return *this;
}

void MMapRegion::close() noexcept {
#ifdef _WIN32
    if (data_ != nullptr) {
        UnmapViewOfFile(data_);
        data_ = nullptr;
    }
    if (mapping_handle_ != nullptr) {
        CloseHandle(static_cast<HANDLE>(mapping_handle_));
        mapping_handle_ = nullptr;
    }
    if (file_handle_ != nullptr) {
        CloseHandle(static_cast<HANDLE>(file_handle_));
        file_handle_ = nullptr;
    }
#else
    if (data_ != nullptr && size_ > 0) {
        munmap(const_cast<uint8_t*>(data_), size_);
        data_ = nullptr;
    }
    if (fd_ >= 0) {
        ::close(fd_);
        fd_ = -1;
    }
#endif
    size_ = 0;
}

MMapRegion MMapRegion::open_readonly(const std::string& path) {
    MMapRegion region;
#ifdef _WIN32
    HANDLE fh = CreateFileA(
        path.c_str(),
        GENERIC_READ,
        FILE_SHARE_READ,
        nullptr,
        OPEN_EXISTING,
        FILE_ATTRIBUTE_NORMAL | FILE_FLAG_RANDOM_ACCESS,
        nullptr);
    if (fh == INVALID_HANDLE_VALUE) {
        throw std::runtime_error("Failed to open file for mmap: " + path);
    }

    LARGE_INTEGER fsize{};
    if (!GetFileSizeEx(fh, &fsize) || fsize.QuadPart <= 0) {
        CloseHandle(fh);
        throw std::runtime_error("Invalid or empty file for mmap: " + path);
    }

    HANDLE mh = CreateFileMappingA(fh, nullptr, PAGE_READONLY, 0, 0, nullptr);
    if (mh == nullptr) {
        CloseHandle(fh);
        throw std::runtime_error("CreateFileMappingA failed for: " + path);
    }

    void* view = MapViewOfFile(mh, FILE_MAP_READ, 0, 0, 0);
    if (view == nullptr) {
        CloseHandle(mh);
        CloseHandle(fh);
        throw std::runtime_error("MapViewOfFile failed for: " + path);
    }

    region.file_handle_ = fh;
    region.mapping_handle_ = mh;
    region.data_ = static_cast<const uint8_t*>(view);
    region.size_ = static_cast<std::size_t>(fsize.QuadPart);
#else
    int fd = ::open(path.c_str(), O_RDONLY);
    if (fd < 0) {
        throw std::runtime_error("Failed to open file for mmap: " + path);
    }

    struct stat st {};
    if (::fstat(fd, &st) != 0 || st.st_size <= 0) {
        ::close(fd);
        throw std::runtime_error("Invalid or empty file for mmap: " + path);
    }

    void* view = ::mmap(nullptr, static_cast<std::size_t>(st.st_size), PROT_READ, MAP_SHARED, fd, 0);
    if (view == MAP_FAILED) {
        ::close(fd);
        throw std::runtime_error("mmap failed for: " + path);
    }
#ifdef MADV_RANDOM
    ::madvise(view, static_cast<std::size_t>(st.st_size), MADV_RANDOM);
#endif
    region.fd_ = fd;
    region.data_ = static_cast<const uint8_t*>(view);
    region.size_ = static_cast<std::size_t>(st.st_size);
#endif
    return region;
}

void write_vdb_file(const std::string& path, const SerializedIndexPayload& payload) {
    VDBHeader hdr{};
    std::memcpy(hdr.magic, "VDB1", 4);
    hdr.version = 1;
    hdr.metric = static_cast<uint32_t>(payload.metric);
    hdr.flags = payload.has_pq ? 1U : 0U;
    hdr.dim = payload.dim;
    hdr.num_vectors = payload.num_vectors;
    hdr.m_hnsw = payload.m_hnsw;
    hdr.ef_construction = payload.ef_construction;
    hdr.max_level = payload.max_level;
    hdr.entry_point = payload.entry_point;
    hdr.pq_subspaces = payload.pq_subspaces;
    hdr.pq_active_centroids = payload.pq_active_centroids;

    uint64_t cursor = align64(sizeof(VDBHeader));

    hdr.vectors_offset = cursor;
    cursor = align64(cursor + payload.vectors.size_bytes());

    hdr.pq_centroids_offset = cursor;
    cursor = align64(cursor + payload.pq_centroids.size_bytes());

    hdr.pq_norm_sq_offset = cursor;
    cursor = align64(cursor + payload.pq_norm_sq.size_bytes());

    hdr.pq_codes_offset = cursor;
    cursor = align64(cursor + payload.pq_codes.size_bytes());

    hdr.levels_offset = cursor;
    cursor = align64(cursor + payload.levels.size_bytes());

    hdr.l0_links_offset = cursor;
    cursor = align64(cursor + payload.l0_links_flat.size_bytes());

    hdr.upper_offsets_offset = cursor;
    cursor = align64(cursor + payload.upper_offsets.size_bytes());

    hdr.upper_links_offset = cursor;
    cursor = align64(cursor + payload.upper_links_flat.size_bytes());

    hdr.ext_ids_offset = cursor;
    cursor = align64(cursor + payload.ext_ids.size_bytes());

    hdr.total_file_bytes = cursor;
    hdr.reserved = 0;
    hdr.header_crc32 = crc32_ieee(
        reinterpret_cast<const uint8_t*>(&hdr), offsetof(VDBHeader, header_crc32));

    std::ofstream ofs(path, std::ios::binary | std::ios::trunc);
    if (!ofs.is_open()) {
        throw std::runtime_error("Cannot open VDB output file: " + path);
    }

    ofs.write(reinterpret_cast<const char*>(&hdr), sizeof(VDBHeader));
    write_zero_pad(ofs, hdr.vectors_offset - sizeof(VDBHeader));

    auto write_aligned_section = [&](uint64_t section_start, auto span_data, uint64_t next_start) {
        (void)section_start;
        write_span(ofs, span_data);
        const uint64_t written = span_data.size_bytes();
        const uint64_t target_len = next_start - section_start;
        if (target_len > written) {
            write_zero_pad(ofs, target_len - written);
        }
    };

    write_aligned_section(hdr.vectors_offset, payload.vectors, hdr.pq_centroids_offset);
    write_aligned_section(hdr.pq_centroids_offset, payload.pq_centroids, hdr.pq_norm_sq_offset);
    write_aligned_section(hdr.pq_norm_sq_offset, payload.pq_norm_sq, hdr.pq_codes_offset);
    write_aligned_section(hdr.pq_codes_offset, payload.pq_codes, hdr.levels_offset);
    write_aligned_section(hdr.levels_offset, payload.levels, hdr.l0_links_offset);
    write_aligned_section(hdr.l0_links_offset, payload.l0_links_flat, hdr.upper_offsets_offset);
    write_aligned_section(hdr.upper_offsets_offset, payload.upper_offsets, hdr.upper_links_offset);
    write_aligned_section(hdr.upper_links_offset, payload.upper_links_flat, hdr.ext_ids_offset);
    write_aligned_section(hdr.ext_ids_offset, payload.ext_ids, hdr.total_file_bytes);

    ofs.flush();
    if (!ofs.good()) {
        throw std::runtime_error("I/O error writing VDB file: " + path);
    }
}

const VDBHeader& validate_vdb_region(const MMapRegion& region) {
    if (!region.is_open() || region.size() < sizeof(VDBHeader)) {
        throw std::runtime_error("VDB file is truncated or invalid");
    }
    const auto* hdr = region.ptr_at<VDBHeader>(0);
    if (std::memcmp(hdr->magic, "VDB1", 4) != 0) {
        throw std::runtime_error("Invalid VDB magic header");
    }
    if (hdr->version != 1) {
        throw std::runtime_error("Unsupported VDB version");
    }
    const uint32_t expected_crc = crc32_ieee(
        region.data(), offsetof(VDBHeader, header_crc32));
    if (hdr->header_crc32 != expected_crc) {
        throw std::runtime_error("VDB header CRC32 verification failed (corrupted index)");
    }
    if (hdr->total_file_bytes > region.size()) {
        throw std::runtime_error("VDB file size smaller than header total_file_bytes");
    }
    if (hdr->metric > 2U) {
        throw std::runtime_error("Invalid distance metric in VDB header");
    }

    auto check_bounds = [&](uint64_t offset, uint64_t byte_len) {
        if (offset > hdr->total_file_bytes || byte_len > hdr->total_file_bytes - offset) {
            throw std::runtime_error("VDB section bounds exceed file size");
        }
    };

    const uint64_t n = hdr->num_vectors;
    const uint64_t d = hdr->dim;
    check_bounds(hdr->vectors_offset, n * d * sizeof(float));
    check_bounds(hdr->levels_offset, n * sizeof(uint32_t));
    check_bounds(hdr->l0_links_offset, n * (1ULL + 2ULL * hdr->m_hnsw) * sizeof(uint32_t));
    check_bounds(hdr->upper_offsets_offset, (n + 1ULL) * sizeof(uint64_t));
    check_bounds(hdr->ext_ids_offset, n * sizeof(uint64_t));

    if ((hdr->flags & 1U) != 0U && n > 0) {
        if (hdr->pq_subspaces == 0 || d % hdr->pq_subspaces != 0) {
            throw std::runtime_error("Invalid PQ subspace layout in VDB header");
        }
        const uint64_t ds = d / hdr->pq_subspaces;
        check_bounds(
            hdr->pq_centroids_offset,
            static_cast<uint64_t>(hdr->pq_subspaces) * 256ULL * ds * sizeof(float));
        check_bounds(
            hdr->pq_norm_sq_offset,
            static_cast<uint64_t>(hdr->pq_subspaces) * 256ULL * sizeof(float));
        check_bounds(
            hdr->pq_codes_offset,
            n * static_cast<uint64_t>(hdr->pq_subspaces));
    }

    return *hdr;
}

}  // namespace vectordb
