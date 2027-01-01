// local_packed_kernels.cu — FP64 training kernels from packed host descriptors.
//
// With d = x_i - x_j and a radial function k(|d|) whose derivatives are
//
//   dk/dx_i = -g1 d,    d2k/dx_i dx_j = g1 I - g2 d d^T,
//
// atoms i (molecule a) and j (molecule b) contribute, times the weight of their labels,
//
//   E_a  E_b   :  k
//   F_ac E_b   : -g1 (d . J_ic)
//   E_a  F_bd  :  g1 (d . J_jd)
//   F_ac F_bd  :  g1 (J_ic . J_jd) - g2 (d . J_ic) (d . J_jd)
//
// Every inner product needed is an entry of W^T W, where W holds for each atom the column block
// [x_i, J_i1, ..., J_iD] (only x_i for energies). It is computed in large tiles, the only shape
// for which emulated (Ozaki) FP64 products beat native ones on GPUs with few FP64 units, and each
// tile is then contracted into the molecule-pair blocks of the kernel. Tiles never split the atoms
// of a molecule with one label.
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
constexpr int kForceThreads = 256;
constexpr int kEnergyThreads = 32;
// cuBLAS's own heuristic falls back to native FP64 for short descriptors (168 features, i.e. two
// elements), where emulation is 6x faster. Force it unless the product is small.
constexpr int kMinEagerCols = 512;

// The atoms of one molecule with one label: consecutive blocks of 1 + D columns.
struct Segment {
    int mol;
    int n_atoms;
    int D;
    int col;                          // first column within the tile
    int atom;                         // first atom within the tile
    long long chunk_col;              // first column within the chunk
    long long energy_row, force_row;  // kernel indices of the energy and the first derivative
};

struct Tile {
    int label;
    int seg_begin, seg_end;  // range in the global segment array
    long long chunk_col;
    int n_cols, n_atoms;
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

// Where kernel elements go: RFP storage, or a dense row-major block starting at (row0, col0).
struct Target {
    double *K;
    long long stride;  // order of the kernel (RFP) or columns of the block
    long long row0, col0;
    bool rfp;

    // The kernel is symmetric: element (row, col) is kept in the lower triangle.
    __device__ void add(long long row, long long col, double value, bool atomic) const {
        const long long hi = row > col ? row : col, lo = row > col ? col : row;
        double *p =
            K + (rfp ? kf::rfp_index_upper(stride, lo, hi) : (hi - row0) * stride + (lo - col0));
        if (atomic)
            atomicAdd(p, value);
        else
            *p += value;
    }
};

struct RadialFunction {
    Radial kind;
    double inv_s2;

    __device__ double value(double d2) const {
        switch (kind) {
            case Radial::matern52: {
                const double s2 = 5.0 * inv_s2 * fmax(d2, 0.0), s = sqrt(s2);
                return (1.0 + s + s2 / 3.0) * exp(-s);
            }
            case Radial::rational_quadratic:
                return 1.0 / (1.0 + 0.5 * inv_s2 * d2);
            default:
                return exp(-0.5 * inv_s2 * d2);
        }
    }
    __device__ void derivatives(double d2, double &k, double &g1, double &g2) const {
        switch (kind) {
            case Radial::matern52: {
                const double a2 = 5.0 * inv_s2, s2 = a2 * fmax(d2, 0.0), s = sqrt(s2);
                const double e = exp(-s);
                k = (1.0 + s + s2 / 3.0) * e;
                g1 = a2 / 3.0 * (1.0 + s) * e;
                g2 = a2 * a2 / 3.0 * e;
                return;
            }
            case Radial::rational_quadratic:
                k = value(d2);
                g1 = inv_s2 * k * k;
                g2 = 2.0 * inv_s2 * g1 * k;
                return;
            default:
                k = value(d2);
                g1 = inv_s2 * k;
                g2 = inv_s2 * g1;
        }
    }
};

// A pair of tiles to contract; G = W_a^T W_b with leading dimension ld.
struct TilePair {
    int seg_a, seg_b, n_seg_b;
    long long ld;
    double weight;
    // Both tiles are the same one: skip molecule pairs (and elements) above the diagonal.
    bool diagonal;
    // Tiles of different labels from one chunk: this pair also stands for its transpose, so a
    // molecule pair can occur in both orders, and concurrently.
    bool cross;
};

// Energies only: one thread block per molecule pair.
__global__ void contract_energy_kernel(
    const double *G, const Segment *segs, TilePair t, const double *s_a, const double *s_b,
    RadialFunction radial, Target out
) {
    const int ia = blockIdx.x / t.n_seg_b, ib = blockIdx.x % t.n_seg_b;
    if (t.diagonal && ib > ia) return;
    const Segment a = segs[t.seg_a + ia], b = segs[t.seg_b + ib];
    const double *sa = s_a + a.chunk_col, *sb = s_b + b.chunk_col;
    G += a.col + b.col * t.ld;

    __shared__ double partial[kEnergyThreads];
    double sum = 0.0;
    for (int p = threadIdx.x; p < a.n_atoms * b.n_atoms; p += blockDim.x) {
        const int i = p / b.n_atoms, j = p % b.n_atoms;
        sum += radial.value(sa[i] + sb[j] - 2.0 * G[i + j * t.ld]);
    }
    partial[threadIdx.x] = sum;
    __syncthreads();
    if (threadIdx.x != 0) return;
    for (int i = 1; i < blockDim.x; ++i)
        sum += partial[i];
    sum *= t.cross && a.mol == b.mol ? 2.0 * t.weight : t.weight;
    out.add(a.energy_row, b.energy_row, sum, t.cross);
}

// Energies and derivatives: one thread block per molecule pair. `aux` holds g1 and g2 for every
// pair of atoms of the tiles (ld_aux atoms in b).
__global__ void contract_force_kernel(
    double *G, double *aux, long long ld_aux, const Segment *segs, TilePair t, const double *s_a,
    const double *s_b, RadialFunction radial, Target out
) {
    const int ia = blockIdx.x / t.n_seg_b, ib = blockIdx.x % t.n_seg_b;
    if (t.diagonal && ib > ia) return;
    const Segment a = segs[t.seg_a + ia], b = segs[t.seg_b + ib];
    const int wa = 1 + a.D, wb = 1 + b.D;
    const double *sa = s_a + a.chunk_col, *sb = s_b + b.chunk_col;
    const long long ld = t.ld;
    G += a.col + b.col * ld;
    aux += 2 * (a.atom * ld_aux + b.atom);

    // Per atom pair, in place: G[0,0] = k, G[c,0] = -(d . J_ic), G[0,d] = d . J_jd.
    const int n_pairs = a.n_atoms * b.n_atoms;
    for (int p = threadIdx.x; p < n_pairs; p += blockDim.x) {
        const int i = p / b.n_atoms, j = p % b.n_atoms;
        double *g = G + i * wa + static_cast<long long>(j) * wb * ld;
        double *h = aux + 2 * (i * ld_aux + j);
        double k;
        radial.derivatives(sa[i * wa] + sb[j * wb] - 2.0 * g[0], k, h[0], h[1]);
        g[0] = k;
        for (int c = 1; c < wa; ++c)
            g[c] -= sa[i * wa + c];
        for (int d = 1; d < wb; ++d)
            g[d * ld] -= sb[j * wb + d];
    }
    __syncthreads();

    const bool same = a.mol == b.mol;
    for (int e = threadIdx.x; e < wa * wb; e += blockDim.x) {
        const int c = e / wb, d = e % wb;
        if (same && !t.cross && d > c) continue;
        double sum = 0.0;
        for (int j = 0; j < b.n_atoms; ++j) {
            for (int i = 0; i < a.n_atoms; ++i) {
                const double *g = G + i * wa + static_cast<long long>(j) * wb * ld;
                const double *h = aux + 2 * (i * ld_aux + j);
                if (c > 0 && d > 0)
                    sum += h[0] * g[c + d * ld] + h[1] * g[c] * g[d * ld];
                else if (c > 0)
                    sum += h[0] * g[c];
                else if (d > 0)
                    sum += h[0] * g[d * ld];
                else
                    sum += g[0];
            }
        }
        sum *= t.cross && same && c == d ? 2.0 * t.weight : t.weight;
        const long long row = c == 0 ? a.energy_row : a.force_row + c - 1;
        const long long col = d == 0 ? b.energy_row : b.force_row + d - 1;
        out.add(row, col, sum, t.cross);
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

    void use_current_stream() const { KF_CUBLAS_CHECK(cublasSetStream(h_, current_stream())); }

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

// Molecules are split into blocks, blocks into chunks (uploaded together), chunks by label into
// tiles (multiplied together), and tiles into segments (the atoms of one molecule).
struct PackedKernel::Impl {
    struct Block {
        int chunk_begin, chunk_end;
        long long row0;
    };

    // Kernel indices are grouped by molecule within a block, or energies first for RFP.
    Impl(
        const PackedSet &set, const PackedKernelParams &params, const std::vector<int> &block_mols,
        const PackedKernelOptions &opts, bool energies_first
    )
        : rep_size(set.rep_size),
          radial{params.radial, 1.0 / (params.sigma * params.sigma)},
          labels(params.labels),
          label_weights(params.label_weights) {
        if (set.n_mol <= 0 || set.rep_size <= 0)
            throw std::invalid_argument("packed kernel: empty molecule set");
        if (!(params.sigma > 0.0) || opts.tile_cols <= 0 || opts.mantissa_bits < 0)
            throw std::invalid_argument("packed kernel: invalid parameters");
        if (label_weights.size() != labels.size() * labels.size())
            throw std::invalid_argument("packed kernel: label_weights must be labels x labels");

        Cursor at{0, 0, 0, energies_first ? set.n_mol : 0};
        for (const int n : block_mols) {
            if (n <= 0 || n > set.n_mol - at.mol)
                throw std::invalid_argument("packed kernel: invalid block sizes");
            Block block{static_cast<int>(chunks.size()), 0, energies_first ? 0 : at.row};
            const long long row0 = at.row;
            for (const int end = at.mol + n; at.mol < end;)
                add_chunk(set, opts, energies_first, end, at);
            block.chunk_end = static_cast<int>(chunks.size());
            blocks.push_back(block);
            rows.push_back(at.row - row0);
        }
        if (at.mol != set.n_mol)
            throw std::invalid_argument("packed kernel: blocks must cover all molecules");
        order = at.row;

        // ---- Device buffers ----
        blas = std::make_unique<GemmHandle>(packed_kernel_can_emulate() ? opts.mantissa_bits : 0);
        segs_mem = DeviceAlloc(segs.size() * sizeof(Segment));
        memcpy_sync(
            segs_mem.get(),
            segs.data(),
            segs.size() * sizeof(Segment),
            cudaMemcpyHostToDevice
        );
        long long max_cols = 0;
        std::size_t max_tile = 0, max_atoms = 0;
        for (const auto &ch : chunks) {
            max_cols = std::max(max_cols, ch.n_cols);
            for (const auto &tile : ch.tiles) {
                max_tile = std::max<std::size_t>(max_tile, tile.n_cols);
                max_atoms = std::max<std::size_t>(max_atoms, tile.n_atoms);
            }
        }
        G_mem = DeviceAlloc(max_tile * max_tile * sizeof(double));
        if (derivatives) aux_mem = DeviceAlloc(2 * max_atoms * max_atoms * sizeof(double));
        for (std::size_t i = 0; i < std::min<std::size_t>(2, chunks.size()); ++i) {
            slots[i].W = DeviceAlloc(max_cols * rep_size * sizeof(double));
            slots[i].s = DeviceAlloc(max_cols * sizeof(double));
        }
        uploader = std::make_unique<ChunkUploader>(rep_size);
    }

    // All chunk pairs of blocks (i, j), i >= j.
    void build(int i, int j, const Target &out) {
        blas->use_current_stream();
        const Block &bi = blocks[i], &bj = blocks[j];
        for (int ca = bi.chunk_begin; ca < bi.chunk_end; ++ca) {
            // Rows alternate direction, so the last chunk of one row is the first (or second, after
            // the diagonal) of the next and need not be reloaded.
            const int last = i == j ? ca : bj.chunk_end - 1, n = last - bj.chunk_begin + 1;
            const bool down = (ca - bi.chunk_begin) % 2 == 0;
            const auto partner = [&](int step) {
                return down ? last - step : bj.chunk_begin + step;
            };
            for (int step = 0; step < n; ++step) {
                const int cb = partner(step);
                const DeviceChunk &a = load(ca, cb == ca && step + 1 < n ? partner(step + 1) : cb);
                const DeviceChunk &b = load(cb, ca);
                chunk_pair(chunks[ca], a, chunks[cb], b, ca == cb, out);
            }
        }
    }

    int rep_size;
    RadialFunction radial;
    std::vector<int> labels;
    std::vector<double> label_weights;
    bool derivatives = false;
    std::vector<Block> blocks;
    std::vector<long long> rows;
    long long order = 0;

private:
    struct Cursor {
        int mol;
        long long atom, dX_row, row;
    };

    void add_chunk(
        const PackedSet &set, const PackedKernelOptions &opts, bool energies_first, int mol_end,
        Cursor &at
    ) {
        const std::size_t col_bytes = static_cast<std::size_t>(rep_size) * sizeof(double);
        Chunk ch;
        ch.seg_begin = static_cast<int>(segs.size());
        std::map<int, std::vector<std::pair<Segment, std::vector<AtomColumns>>>> by_label;
        long long cols = 0;
        for (; at.mol < mol_end; ++at.mol) {
            const int m = at.mol, n = set.N[m], D = set.D[m];
            const long long mol_cols = static_cast<long long>(n) * (1 + D);
            if (cols > 0 && (cols + mol_cols) * col_bytes > opts.chunk_bytes) break;
            cols += mol_cols;
            derivatives |= D > 0;
            const long long energy_row = energies_first ? m : at.row;
            const long long force_row = energies_first ? at.row : at.row + 1;
            for (int i = 0; i < n; ++i) {
                auto &group = by_label[set.Z[at.atom + i]];
                if (group.empty() || group.back().first.mol != m)
                    group.push_back({Segment{m, 0, D, 0, 0, 0, energy_row, force_row}, {}});
                group.back().first.n_atoms++;
                const double *J =
                    D == 0 ? nullptr
                           : set.dX + (at.dX_row + static_cast<long long>(i) * D) * rep_size;
                group.back().second.push_back({set.X + (at.atom + i) * rep_size, J, D});
            }
            at.atom += n;
            at.dX_row += static_cast<long long>(n) * D;
            at.row += energies_first ? D : 1 + D;
        }
        for (auto &[label, group] : by_label) {
            bool open = false;
            for (auto &[seg, atoms] : group) {
                const int width = seg.n_atoms * (1 + seg.D);
                if (!open || ch.tiles.back().n_cols + width > opts.tile_cols) {
                    const int s0 = static_cast<int>(segs.size());
                    ch.tiles.push_back({label, s0, s0, ch.n_cols, 0, 0});
                    open = true;
                }
                Tile &tile = ch.tiles.back();
                seg.col = tile.n_cols;
                seg.atom = tile.n_atoms;
                seg.chunk_col = ch.n_cols;
                tile.n_cols += width;
                tile.n_atoms += seg.n_atoms;
                tile.seg_end++;
                ch.n_cols += width;
                segs.push_back(seg);
                ch.atoms.insert(ch.atoms.end(), atoms.begin(), atoms.end());
            }
        }
        ch.seg_end = static_cast<int>(segs.size());
        chunks.push_back(std::move(ch));
    }

    double weight(int label_a, int label_b) const {
        if (labels.empty()) return label_a == label_b ? 1.0 : 0.0;
        const auto index = [&](int label) {
            const auto it = std::find(labels.begin(), labels.end(), label);
            if (it == labels.end())
                throw std::invalid_argument("packed kernel: atom label without weights");
            return static_cast<std::size_t>(it - labels.begin());
        };
        return label_weights[index(label_a) * labels.size() + index(label_b)];
    }

    // Chunk c on the device, evicting any slot but the one holding chunk `keep`.
    const DeviceChunk &load(int c, int keep) {
        for (auto &slot : slots)
            if (slot.index == c) return slot;
        DeviceChunk &slot = slots[0].index == keep ? slots[1] : slots[0];
        const Chunk &ch = chunks[c];
        slot.index = -1;
        uploader->upload(ch, slot.W.as<double>());
        self_dots_kernel<<<ch.seg_end - ch.seg_begin, 128, 0, current_stream()>>>(
            slot.W.as<double>(),
            segs_mem.as<Segment>(),
            ch.seg_begin,
            slot.s.as<double>(),
            rep_size
        );
        KF_CUDA_LAUNCH_CHECK();
        slot.index = c;
        return slot;
    }

    void chunk_pair(
        const Chunk &ca, const DeviceChunk &a, const Chunk &cb, const DeviceChunk &b, bool same,
        const Target &out
    ) {
        for (std::size_t i = 0; i < ca.tiles.size(); ++i) {
            // Within one chunk, tile pairs (i, j) and (j, i) hold the same products.
            const std::size_t end = same ? i + 1 : cb.tiles.size();
            for (std::size_t j = 0; j < end; ++j) {
                const Tile &ta = ca.tiles[i], &tb = cb.tiles[j];
                const double w = weight(ta.label, tb.label);
                if (w == 0.0) continue;
                blas->gemm_tn(
                    ta.n_cols,
                    tb.n_cols,
                    rep_size,
                    a.W.as<double>() + ta.chunk_col * rep_size,
                    b.W.as<double>() + tb.chunk_col * rep_size,
                    G_mem.as<double>(),
                    ta.n_cols
                );
                const int nb = tb.seg_end - tb.seg_begin;
                const TilePair pair{
                    ta.seg_begin,
                    tb.seg_begin,
                    nb,
                    ta.n_cols,
                    w,
                    same && i == j,
                    same && ta.label != tb.label,
                };
                contract(pair, (ta.seg_end - ta.seg_begin) * nb, tb.n_atoms, a, b, out);
            }
        }
    }

    void contract(
        const TilePair &pair, int n_blocks, int n_atoms_b, const DeviceChunk &a,
        const DeviceChunk &b, const Target &out
    ) {
        if (derivatives) {
            contract_force_kernel<<<n_blocks, kForceThreads, 0, current_stream()>>>(
                G_mem.as<double>(),
                aux_mem.as<double>(),
                n_atoms_b,
                segs_mem.as<Segment>(),
                pair,
                a.s.as<double>(),
                b.s.as<double>(),
                radial,
                out
            );
        } else {
            contract_energy_kernel<<<n_blocks, kEnergyThreads, 0, current_stream()>>>(
                G_mem.as<double>(),
                segs_mem.as<Segment>(),
                pair,
                a.s.as<double>(),
                b.s.as<double>(),
                radial,
                out
            );
        }
        KF_CUDA_LAUNCH_CHECK();
    }

    std::vector<Chunk> chunks;
    std::vector<Segment> segs;
    std::unique_ptr<GemmHandle> blas;
    std::unique_ptr<ChunkUploader> uploader;
    DeviceAlloc segs_mem, G_mem, aux_mem;
    DeviceChunk slots[2];
};

PackedKernel::PackedKernel(
    const PackedSet &set, const PackedKernelParams &params, const std::vector<int> &block_mols,
    const PackedKernelOptions &opts
)
    : impl_(std::make_unique<Impl>(set, params, block_mols, opts, false)) {}

PackedKernel::~PackedKernel() = default;

const std::vector<long long> &PackedKernel::block_rows() const {
    return impl_->rows;
}

void PackedKernel::block(int i, int j, double *d_out) {
    const int n = static_cast<int>(impl_->blocks.size());
    if (j < 0 || i < j || i >= n)
        throw std::invalid_argument("packed kernel: block (i, j) needs 0 <= j <= i < n_blocks");
    const long long rows = impl_->rows[i], cols = impl_->rows[j];
    memset_async(d_out, 0, static_cast<std::size_t>(rows) * cols * sizeof(double));
    impl_->build(i, j, {d_out, cols, impl_->blocks[i].row0, impl_->blocks[j].row0, false});
}

void kernel_full_symm_rfp_packed(
    const PackedSet &set, const PackedKernelParams &params, double *d_K_rfp,
    const PackedKernelOptions &opts
) {
    PackedKernel::Impl impl(set, params, {set.n_mol}, opts, true);
    const long long n = impl.order;
    memset_async(d_K_rfp, 0, static_cast<std::size_t>(n) * (n + 1) / 2 * sizeof(double));
    impl.build(0, 0, {d_K_rfp, n, 0, 0, true});
}

}  // namespace kf::cuda::local
