// local_packed_kernels.cu — FP64 energy + force kernel from packed host derivatives.
//
// With d = x_i - x_j and k = exp(-|d|^2 / (2 sigma^2)), atoms i (molecule a) and j (molecule b)
// with equal labels contribute
//
//   E_a  E_b   :  k
//   F_ac E_b   : -k (d . J_ic) / sigma^2
//   E_a  F_bd  :  k (d . J_jd) / sigma^2
//   F_ac F_bd  :  k [ (J_ic . J_jd) / sigma^2 - (d . J_ic) (d . J_jd) / sigma^4 ]
//
// Every inner product needed is an entry of W^T W, where W holds for each atom the column block
// [x_i, J_i1, ..., J_iD]. It is computed in large tiles, the only shape for which emulated
// (Ozaki) FP64 products beat native ones on GPUs with few FP64 units, and each tile is then
// contracted into the molecule-pair blocks of the kernel. Tiles never split a molecule, so every
// kernel element is written by one thread at a time.
//
// W lives in host memory; at most two chunks of it are on the GPU.

#include "common/rfp_index.hpp"
#include "cuda/kernels/local_packed_kernels.hpp"

#include <algorithm>
#include <cmath>
#include <cstring>
#include <map>
#include <memory>
#include <stdexcept>
#include <vector>

#include "cuda/common/device.cuh"

// The emulation API is in the cuBLAS headers from 13.1 on; the Ozaki-II scheme needs 13.7 at run
// time.
#define KF_HAS_FP64_EMULATION (CUBLAS_VERSION >= 130100)

namespace kf::cuda::local {
namespace {

constexpr int kMinEmulationVersion = 130700;
constexpr std::size_t kEmulationWorkspace = std::size_t{1} << 30;
constexpr std::size_t kStagingBytes = std::size_t{64} << 20;
constexpr int kContractThreads = 256;
// cuBLAS's own heuristic falls back to native FP64 for short descriptors (168 features, i.e. two
// elements), where emulation is 6x faster. Force it unless the product is small.
constexpr int kMinEagerCols = 512;

// The atoms of one molecule with one label: consecutive blocks of 1 + D columns.
struct Segment {
    int mol;
    int n_atoms;
    int D;
    int col;              // first column within the tile
    long long chunk_col;  // first column within the chunk
    long long force_row;  // kernel index of the molecule's first force component
};

struct Tile {
    int label;
    int seg_begin, seg_end;  // range in the global segment array
    long long chunk_col;
    int n_cols;
};

// One atom's columns in host memory, in the order they are stored in a chunk.
struct AtomColumns {
    const double *x, *J;
    int D;
};

struct Chunk {
    std::vector<AtomColumns> atoms;
    std::vector<Tile> tiles;
    int seg_begin = 0, seg_end = 0;
    long long n_cols = 0;
};

// s[c] = x_i . W[:, c] for every column c of atom i's block (s = |x_i|^2 for the first).
__global__ void self_dots_kernel(
    const double *W, const Segment *segs, int seg_begin, double *s, int rep_size
) {
    const Segment g = segs[seg_begin + blockIdx.x];
    const int width = 1 + g.D;
    const int total = g.n_atoms * width;
    for (int t = threadIdx.x; t < total; t += blockDim.x) {
        const long long x_col = g.chunk_col + static_cast<long long>(t / width) * width;
        const double *x = W + x_col * rep_size;
        const double *w = W + (g.chunk_col + t) * rep_size;
        double sum = 0.0;
        for (int k = 0; k < rep_size; ++k)
            sum += x[k] * w[k];
        s[g.chunk_col + t] = sum;
    }
}

// Contract the tile G = W_a^T W_b into the kernel, one thread block per molecule pair.
__global__ void contract_tile_kernel(
    double *G, long long ld, const Segment *segs, int seg_a, int seg_b, int n_seg_b, bool diagonal,
    const double *s_a, const double *s_b, double inv_s2, long long BIG, double *K_rfp
) {
    const int ia = blockIdx.x / n_seg_b, ib = blockIdx.x % n_seg_b;
    if (diagonal && ib > ia) return;
    const Segment a = segs[seg_a + ia], b = segs[seg_b + ib];
    const int wa = 1 + a.D, wb = 1 + b.D;
    const double *sa = s_a + a.chunk_col, *sb = s_b + b.chunk_col;
    G += a.col + b.col * ld;

    // Per atom pair, in place: G[0,0] = k, G[c,0] = -(d . J_ic) / s^2, G[0,d] = (d . J_jd) / s^2.
    const int n_pairs = a.n_atoms * b.n_atoms;
    for (int p = threadIdx.x; p < n_pairs; p += blockDim.x) {
        const int i = (p / b.n_atoms) * wa, j = (p % b.n_atoms) * wb;
        double *g = G + i + j * ld;
        g[0] = exp(-0.5 * inv_s2 * (sa[i] + sb[j] - 2.0 * g[0]));
        for (int c = 1; c < wa; ++c)
            g[c] = inv_s2 * (g[c] - sa[i + c]);
        for (int d = 1; d < wb; ++d)
            g[d * ld] = inv_s2 * (g[d * ld] - sb[j + d]);
    }
    __syncthreads();

    const bool same = a.mol == b.mol;
    for (int t = threadIdx.x; t < wa * wb; t += blockDim.x) {
        const int c = t / wb, d = t % wb;
        if (same && d > c) continue;
        double sum = 0.0;
        for (int j = 0; j < b.n_atoms; ++j) {
            for (int i = 0; i < a.n_atoms; ++i) {
                const double *g = G + i * wa + static_cast<long long>(j) * wb * ld;
                double v = 1.0;
                if (c > 0 && d > 0)
                    v = inv_s2 * g[c + d * ld] + g[c] * g[d * ld];
                else if (c > 0)
                    v = g[c];
                else if (d > 0)
                    v = g[d * ld];
                sum += g[0] * v;
            }
        }
        const long long row = c == 0 ? a.mol : a.force_row + c - 1;
        const long long col = d == 0 ? b.mol : b.force_row + d - 1;
        K_rfp[kf::rfp_index_upper(BIG, row < col ? row : col, row < col ? col : row)] += sum;
    }
}

// cuBLAS handle of its own: PyTorch's is shared, and emulation settings and workspace are sticky.
class GemmHandle {
public:
    explicit GemmHandle(int mantissa_bits) {
        KF_CUBLAS_CHECK(cublasCreate(&h_));
        try {
            KF_CUBLAS_CHECK(cublasSetStream(h_, current_stream()));
            if (mantissa_bits > 0) enable_emulation(mantissa_bits);
        } catch (...) {
            cublasDestroy(h_);
            throw;
        }
    }
    ~GemmHandle() { cublasDestroy(h_); }
    GemmHandle(const GemmHandle &) = delete;
    GemmHandle &operator=(const GemmHandle &) = delete;

    void gemm_tn(int m, int n, int k, const double *A, const double *B, double *C, long long ldc)
        const {
        const double one = 1.0, zero = 0.0;
#if KF_HAS_FP64_EMULATION
        if (workspace_.get() != nullptr) {
            const bool eager = std::min(m, n) >= kMinEagerCols;
            KF_CUBLAS_CHECK(cublasSetEmulationStrategy(
                h_,
                eager ? CUBLAS_EMULATION_STRATEGY_EAGER : CUBLAS_EMULATION_STRATEGY_PERFORMANT
            ));
        }
#endif
        KF_CUBLAS_CHECK(cublasDgemm(
            h_,
            CUBLAS_OP_T,
            CUBLAS_OP_N,
            m,
            n,
            k,
            &one,
            A,
            k,
            B,
            k,
            &zero,
            C,
            static_cast<int>(ldc)
        ));
    }

private:
    void enable_emulation(int bits) {
#if KF_HAS_FP64_EMULATION
        workspace_ = DeviceAlloc(kEmulationWorkspace);
        KF_CUBLAS_CHECK(cublasSetWorkspace(h_, workspace_.get(), kEmulationWorkspace));
        KF_CUBLAS_CHECK(cublasSetMathMode(h_, CUBLAS_FP64_EMULATED_FIXEDPOINT_MATH));
        KF_CUBLAS_CHECK(
            cublasSetFixedPointEmulationMantissaControl(h_, CUDA_EMULATION_MANTISSA_CONTROL_FIXED)
        );
        KF_CUBLAS_CHECK(cublasSetFixedPointEmulationMaxMantissaBitCount(h_, bits));
#else
        (void)bits;
#endif
    }

    cublasHandle_t h_ = nullptr;
    DeviceAlloc workspace_;
};

// Copies chunks to the device through two small pinned buffers: one is filled while the other is
// in flight, and the GPU keeps working on earlier tiles meanwhile.
class ChunkUploader {
public:
    explicit ChunkUploader(int rep_size) : rep_(rep_size) {
        for (auto &b : buf_) {
            b.cols = std::max<std::size_t>(1, kStagingBytes / (rep_ * sizeof(double)));
            KF_CUDA_CHECK(cudaMallocHost(&b.host, b.cols * rep_ * sizeof(double)));
            KF_CUDA_CHECK(cudaEventCreate(&b.done));
        }
    }
    ~ChunkUploader() {
        for (auto &b : buf_) {
            if (b.done != nullptr) {
                cudaEventSynchronize(b.done);
                cudaEventDestroy(b.done);
            }
            if (b.host != nullptr) cudaFreeHost(b.host);
        }
    }
    ChunkUploader(const ChunkUploader &) = delete;
    ChunkUploader &operator=(const ChunkUploader &) = delete;

    void upload(const Chunk &chunk, double *dst) {
        dst_ = dst;
        for (const auto &atom : chunk.atoms) {
            put(atom.x, 1);
            put(atom.J, atom.D);
        }
        flush();
    }

private:
    struct Buffer {
        void *host = nullptr;
        cudaEvent_t done = nullptr;
        std::size_t cols = 0;
    };

    void put(const double *src, std::size_t cols) {
        while (cols > 0) {
            Buffer &b = buf_[cur_];
            if (fill_ == 0) KF_CUDA_CHECK(cudaEventSynchronize(b.done));
            const std::size_t n = std::min(cols, b.cols - fill_);
            std::memcpy(
                static_cast<double *>(b.host) + fill_ * rep_,
                src,
                n * rep_ * sizeof(double)
            );
            fill_ += n;
            src += n * rep_;
            cols -= n;
            if (fill_ == b.cols) flush();
        }
    }
    void flush() {
        if (fill_ == 0) return;
        Buffer &b = buf_[cur_];
        const std::size_t bytes = fill_ * rep_ * sizeof(double);
        KF_CUDA_CHECK(cudaMemcpyAsync(dst_, b.host, bytes, cudaMemcpyHostToDevice, current_stream())
        );
        KF_CUDA_CHECK(cudaEventRecord(b.done, current_stream()));
        dst_ += fill_ * rep_;
        fill_ = 0;
        cur_ = 1 - cur_;
    }

    std::size_t rep_, fill_ = 0;
    Buffer buf_[2];
    int cur_ = 0;
    double *dst_ = nullptr;
};

// One chunk of W on the device, with its self products.
struct DeviceChunk {
    DeviceAlloc W, s;
    int index = -1;
};

}  // namespace

bool packed_kernel_can_emulate() {
#if KF_HAS_FP64_EMULATION
    int version = 0;
    KF_CUBLAS_CHECK(cublasGetVersion(blas_handle(), &version));
    return version >= kMinEmulationVersion;
#else
    return false;
#endif
}

void kernel_full_symm_rfp_packed(
    const double *h_X, const double *h_dX, const int *h_Z, const int *h_N, const int *h_D,
    double *d_K_rfp, double sigma, int nm, int rep_size, const PackedKernelOptions &opts
) {
    if (nm <= 0 || rep_size <= 0)
        throw std::invalid_argument("kernel_full_symm_rfp_packed: empty molecule set");
    if (opts.tile_cols <= 0 || opts.mantissa_bits < 0)
        throw std::invalid_argument("kernel_full_symm_rfp_packed: invalid options");
    const std::size_t col_bytes = static_cast<std::size_t>(rep_size) * sizeof(double);

    // ---- Layout: molecules -> chunks -> labels -> tiles -> segments ----
    std::vector<Chunk> chunks;
    std::vector<Segment> segs;
    long long atom0 = 0, col0 = 0, force_row = nm;
    int max_tile = 0;
    for (int m = 0; m < nm;) {
        Chunk ch;
        ch.seg_begin = static_cast<int>(segs.size());
        std::map<int, std::vector<std::pair<Segment, std::vector<AtomColumns>>>> by_label;
        for (long long cols = 0; m < nm; ++m) {
            const long long mol_cols = static_cast<long long>(h_N[m]) * (1 + h_D[m]);
            if (cols > 0 && (cols + mol_cols) * col_bytes > opts.chunk_bytes) break;
            cols += mol_cols;
            for (int i = 0; i < h_N[m]; ++i) {
                auto &group = by_label[h_Z[atom0 + i]];
                if (group.empty() || group.back().first.mol != m)
                    group.push_back({Segment{m, 0, h_D[m], 0, 0, force_row}, {}});
                group.back().first.n_atoms++;
                group.back().second.push_back(
                    {h_X + (atom0 + i) * rep_size,
                     h_dX + (col0 + static_cast<long long>(i) * h_D[m]) * rep_size,
                     h_D[m]}
                );
            }
            atom0 += h_N[m];
            col0 += static_cast<long long>(h_N[m]) * h_D[m];
            force_row += h_D[m];
        }
        for (auto &[label, group] : by_label) {
            bool open = false;
            for (auto &[seg, atoms] : group) {
                const int width = seg.n_atoms * (1 + seg.D);
                if (!open || ch.tiles.back().n_cols + width > opts.tile_cols) {
                    const int s0 = static_cast<int>(segs.size());
                    ch.tiles.push_back({label, s0, s0, ch.n_cols, 0});
                    open = true;
                }
                Tile &tile = ch.tiles.back();
                seg.col = tile.n_cols;
                seg.chunk_col = ch.n_cols;
                tile.n_cols += width;
                tile.seg_end++;
                ch.n_cols += width;
                max_tile = std::max(max_tile, tile.n_cols);
                segs.push_back(seg);
                ch.atoms.insert(ch.atoms.end(), atoms.begin(), atoms.end());
            }
        }
        ch.seg_end = static_cast<int>(segs.size());
        chunks.push_back(std::move(ch));
    }
    const long long BIG = force_row;
    memset_async(d_K_rfp, 0, static_cast<std::size_t>(BIG) * (BIG + 1) / 2 * sizeof(double));
    if (segs.empty()) return;

    // ---- Device buffers ----
    const cudaStream_t stream = current_stream();
    const double inv_s2 = 1.0 / (sigma * sigma);
    const GemmHandle blas(packed_kernel_can_emulate() ? opts.mantissa_bits : 0);
    DeviceAlloc segs_mem(segs.size() * sizeof(Segment));
    memcpy_sync(segs_mem.get(), segs.data(), segs.size() * sizeof(Segment), cudaMemcpyHostToDevice);
    const Segment *d_segs = segs_mem.as<Segment>();
    DeviceAlloc G_mem(static_cast<std::size_t>(max_tile) * max_tile * sizeof(double));
    double *G = G_mem.as<double>();

    long long max_cols = 0;
    for (const auto &ch : chunks)
        max_cols = std::max(max_cols, ch.n_cols);
    DeviceChunk slots[2];
    for (std::size_t i = 0; i < std::min<std::size_t>(2, chunks.size()); ++i) {
        slots[i].W = DeviceAlloc(max_cols * col_bytes);
        slots[i].s = DeviceAlloc(max_cols * sizeof(double));
    }
    ChunkUploader uploader(rep_size);

    // Chunk c on the device, evicting any slot but the one holding chunk `keep`.
    const auto load = [&](int c, int keep) -> DeviceChunk & {
        for (auto &slot : slots)
            if (slot.index == c) return slot;
        DeviceChunk &slot = (slots[0].index == keep && keep >= 0) ? slots[1] : slots[0];
        const Chunk &ch = chunks[c];
        uploader.upload(ch, slot.W.as<double>());
        if (ch.seg_end > ch.seg_begin) {
            self_dots_kernel<<<ch.seg_end - ch.seg_begin, 128, 0, stream>>>(
                slot.W.as<double>(),
                d_segs,
                ch.seg_begin,
                slot.s.as<double>(),
                rep_size
            );
            KF_CUDA_LAUNCH_CHECK();
        }
        slot.index = c;
        return slot;
    };

    const auto run_tile = [&](const Tile &ta,
                              const DeviceChunk &a,
                              const Tile &tb,
                              const DeviceChunk &b,
                              bool diagonal) {
        blas.gemm_tn(
            ta.n_cols,
            tb.n_cols,
            rep_size,
            a.W.as<double>() + ta.chunk_col * rep_size,
            b.W.as<double>() + tb.chunk_col * rep_size,
            G,
            ta.n_cols
        );
        const int na = ta.seg_end - ta.seg_begin, nb = tb.seg_end - tb.seg_begin;
        contract_tile_kernel<<<na * nb, kContractThreads, 0, stream>>>(
            G,
            ta.n_cols,
            d_segs,
            ta.seg_begin,
            tb.seg_begin,
            nb,
            diagonal,
            a.s.as<double>(),
            b.s.as<double>(),
            inv_s2,
            BIG,
            d_K_rfp
        );
        KF_CUDA_LAUNCH_CHECK();
    };

    // ---- Lower triangle of chunk pairs. Rows alternate direction, so the last chunk of one row
    //      is the first (or second, after the diagonal) of the next and need not be reloaded ----
    const int nc = static_cast<int>(chunks.size());
    for (int ca = 0; ca < nc; ++ca) {
        const auto partner = [&](int step) { return ca % 2 == 0 ? ca - step : step; };
        for (int step = 0; step <= ca; ++step) {
            const int cb = partner(step);
            DeviceChunk &a = load(ca, cb == ca && step < ca ? partner(step + 1) : cb);
            DeviceChunk &b = load(cb, ca);
            const auto &tiles_a = chunks[ca].tiles;
            const auto &tiles_b = chunks[cb].tiles;
            for (std::size_t i = 0; i < tiles_a.size(); ++i) {
                const std::size_t end = ca == cb ? i + 1 : tiles_b.size();
                for (std::size_t j = 0; j < end; ++j)
                    if (tiles_a[i].label == tiles_b[j].label)
                        run_tile(tiles_a[i], a, tiles_b[j], b, ca == cb && i == j);
            }
        }
    }
}

}  // namespace kf::cuda::local
