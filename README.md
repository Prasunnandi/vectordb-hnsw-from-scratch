# vectordb-hnsw-from-scratch

![C++20](https://img.shields.io/badge/C%2B%2B-20-00599C?style=flat-square&logo=cplusplus)
![SIMD](https://img.shields.io/badge/SIMD-AVX2%20%2B%20FMA-FF6F00?style=flat-square)
![Quantization](https://img.shields.io/badge/Quantization-PQ8%20(32x)-2E7D32?style=flat-square)
![Storage](https://img.shields.io/badge/Storage-Zero--Copy%20mmap-6A1B9A?style=flat-square)
![API](https://img.shields.io/badge/API-FastAPI%20%2B%20Python%203.13-009688?style=flat-square)

A high-performance, zero-external-C++-dependency **Disk-Backed Vector Search Engine** implemented from scratch in **C++20**, combining **Hierarchical Navigable Small World (HNSW)** graphs, **8-bit Product Quantization (PQ8)** with Asymmetric Distance Computation (ADC), runtime-dispatched **AVX2 + FMA SIMD kernels**, and a **64-byte aligned zero-copy `mmap` binary storage engine** (`VDB1`).

---

## Architecture

```
                        +---------------------------------------+
                        |      FastAPI Service (src/api.py)     |
                        |  GET /health  /stats  /benchmark      |
                        |  POST /search (pq8 | fp32 | exact)    |
                        +-------------------+-------------------+
                                            | JSON-Line Stdio IPC
                                            v
+-------------------------------------------------------------------------------+
|                     C++20 Vector Engine (build/vectordb_cli)                  |
|                                                                               |
|  +-----------------------+     +-------------------------------------------+  |
|  | Stage 1: HNSW + PQ8   |     | Stage 2: Exact Rescore & SIMD Kernels     |  |
|  | - Upper Greedy Descent| --> | - Runtime CPUID Dispatch (AVX2+FMA/Scalar)|  |
|  | - L0 Beam Search      |     | - Top-(K * rerank_factor) FP32 Rescore  |  |
|  | - 4-Way ADC LUT Scan  |     | - L2, Inner Product, and Cosine Metrics   |  |
|  +-----------+-----------+     +---------------------+---------------------+  |
|              |                                       |                        |
|              +-------------------+-------------------+                        |
|                                  v                                            |
|              +-----------------------------------------------+                |
|              |  Zero-Copy OS Page Cache Mapping (MMapRegion)  |                |
|              |  Win32 MapViewOfFile  |  POSIX mmap + madvise |                |
|              +-----------------------+-----------------------+                |
+--------------------------------------|----------------------------------------+
                                       |
                                       v
+-------------------------------------------------------------------------------+
|                     On-Disk VDB1 Binary Format (64B Aligned)                  |
| [Header 144B + CRC32] [Raw FP32 Vectors] [PQ8 Codebooks + Codes]              |
| [Node Levels] [Fixed-Stride L0 Slots (1+2M)] [CSR Upper Links] [Ext IDs]      |
+-------------------------------------------------------------------------------+
```

---

## Mathematical Foundations

### 1. Hierarchical Navigable Small World (HNSW) Graph
Each inserted vector $x_i \in \mathbb{R}^D$ is assigned a maximum layer $\ell_i$ sampled from an exponentially decaying probability distribution:

$$\ell_i = \left\lfloor -\ln\big(U(0, 1)\big) \cdot m_L \right\rfloor, \qquad m_L = \frac{1}{\ln(M)}$$

During construction, greedy descent locates an entry point from $L_{\max}$ down to $\ell_i + 1$, followed by beam searches of width $\text{ef}_{\text{construction}}$ on layers $\min(\ell_i, L_{\max}) \dots 0$. Neighbor pruning enforces **Algorithm 4 angular diversity**, retaining candidate $e$ into selected set $R$ only when:

$$d(q, e) < \min_{r \in R} d(e, r)$$

with `keepPrunedConnections` fallback up to $M_{\max}$ ($2M$ on Layer 0, $M$ on upper layers).

### 2. Product Quantization (PQ8) & Asymmetric Distance Computation (ADC)
Each $D$-dimensional vector $x$ is partitioned into $M_{pq}$ disjoint subspaces of dimension $d_s = D / M_{pq}$:

$$x = \big[x^{(0)}, x^{(1)}, \dots, x^{(M_{pq}-1)}\big], \qquad x^{(m)} \in \mathbb{R}^{d_s}$$

Subspace codebooks $\mathcal{C}^{(m)} = \{c_{m,0}, \dots, c_{m,K-1}\}$ ($K \le 256$, stored as `uint8_t` codes) are trained via **K-Means++ seeding** and **Lloyd's iterations** with empty-cluster donor splitting. At query time, a precomputed lookup table $T \in \mathbb{R}^{M_{pq} \times 256}$ reduces every candidate distance evaluation to $M_{pq}$ cache-resident table lookups:

$$\tilde{d}_{\text{L2}}^2(q, \hat{x}) = \sum_{m=0}^{M_{pq}-1} \big\|q^{(m)} - c_{m, \text{code}_m(x)}\big\|_2^2 = \sum_{m=0}^{M_{pq}-1} T[m, \text{code}_m(x)]$$

For Cosine distance on unnormalized or normalized vectors, centroid squared norms $\big\|c_{m,k}\big\|_2^2$ are precomputed so ADC evaluates:

$$\tilde{d}_{\cos}(q, \hat{x}) = 1 - \frac{\sum_{m=0}^{M_{pq}-1} \langle q^{(m)}, c_{m, \text{code}_m(x)} \rangle}{\|q\|_2 \sqrt{\sum_{m=0}^{M_{pq}-1} \|c_{m, \text{code}_m(x)}\|_2^2}}$$

With $D=64$ (`float32`, 256 bytes) and $M_{pq}=8$ (`uint8_t`, 8 bytes), PQ8 achieves a **$32.0\times$ vector memory compression ratio**, followed by exact FP32 SIMD rescoring over the top $K \times \text{rerank\_factor}$ candidates mapped from disk.

### 3. Signal-to-Quantization-Noise Ratio (SQNR)

$$\text{SQNR}_{\text{dB}} = 10 \log_{10} \left( \frac{\sum_{i=1}^{N} \|x_i\|_2^2}{\sum_{i=1}^{N} \|x_i - \hat{x}_i\|_2^2} \right)$$

---

## Dataset Schema (`data/corpus_embeddings.csv`)

The benchmark fixture contains **98 deterministic 64-D unit-normalized embeddings** spanning **8 AI Systems & Storage domains** (`hnsw_graphs`, `product_quantization`, `simd_kernels`, `mmap_storage`, `lsm_compaction`, `wal_recovery`, `kv_caching`, `vector_reranking`):

| Column | Type | Description |
| :--- | :--- | :--- |
| `id` | `uint64` | Unique document identifier (`0..97`) |
| `cluster` | `uint32` | Semantic domain index (`0..7`) |
| `category` | `string` | Storage/systems topic label |
| `title` | `string` | Technical topic title |
| `v0 .. v63` | `float32` | 64-dimensional L2-normalized embedding components |

---

## Project Layout

```
vectordb-hnsw-from-scratch/
├── include/vectordb/
│   ├── simd_distance.hpp    # Runtime AVX2+FMA & scalar fallback kernels + 4-way ADC
│   ├── pq.hpp               # PQ8 ProductQuantizer interface & diagnostics
│   ├── mmap_store.hpp       # VDB1 64B-aligned binary header, CRC32 & RAII MMapRegion
│   └── hnsw.hpp             # HNSWIndex builder & zero-copy MMapHNSWIndex reader
├── src/
│   ├── pq.cpp               # K-Means++ init, Lloyd solver, empty-cluster split, LUT/ADC
│   ├── mmap_store.cpp       # Cross-platform Win32/POSIX mmap & VDB1 serializer/validator
│   ├── hnsw.cpp             # HNSW Algorithm 4 graph engine & two-stage PQ8+FP32 search
│   ├── main.cpp             # CLI benchmark, index builder & stdio JSON-line worker
│   └── api.py               # FastAPI REST wrapper over live C++20 mmap worker
├── tests/
│   ├── test_engine.cpp      # C++20 SIMD, PQ8 SQNR/ADC, mmap parity & recall test suite
│   └── test_api.py          # Python schema, CLI JSON & FastAPI TestClient suite
├── data/corpus_embeddings.csv
├── CMakeLists.txt
├── Dockerfile
└── docker-compose.yml
```

---

## Quickstart

### Build & Run C++20 Engine Tests
```bash
mkdir -p build
g++ -O2 -std=c++20 -Wall -Wextra -Wpedantic -Iinclude \
    src/pq.cpp src/mmap_store.cpp src/hnsw.cpp tests/test_engine.cpp \
    -o build/test_engine
./build/test_engine
```

### Build CLI & Run Benchmark
```bash
g++ -O3 -std=c++20 -Wall -Wextra -Wpedantic -Iinclude \
    src/pq.cpp src/mmap_store.cpp src/hnsw.cpp src/main.cpp \
    -o build/vectordb_cli
./build/vectordb_cli --benchmark --corpus data/corpus_embeddings.csv --index build/corpus.vdb
```

### Run Python End-to-End & FastAPI Suite
```bash
python -B tests/test_api.py
```

### Launch REST API (or Docker Compose)
```bash
uvicorn src.api:app --host 0.0.0.0 --port 8080
# or: docker compose up --build
```

---

## Verified Benchmark Summary

Measured locally with `g++ 13.1.0` (`-O2 -std=c++20`) using runtime-dispatched `avx2-fma` kernels:

| Benchmark | Vectors x Dim | PQ Compression | SQNR (dB) | Exact R@10 | PQ8 Raw R@10 | PQ8 + Rerank R@10 | Query p50 / p99 |
| :--- | :--- | :--- | :--- | :--- | :--- | :--- | :--- |
| `corpus_embeddings.csv` | `98 x 64` | `32.0x` (24 centroids) | `6.15 dB` | `1.0000` | — | `0.9980` | `13.8 us` / `22.0 us` |
| Synthetic Clustered (Test) | `1000 x 64` | `32.0x` (256 centroids) | `12.94 dB` | `1.0000` | `0.5440` | `1.0000` | — |
