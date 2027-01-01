"""Kernel regression on the GPU with a training kernel larger than GPU memory.

:class:`TiledCholesky` factors a matrix that is given block by block and keeps the factor in host
memory, and :func:`solve_packed` uses it to train on packed local descriptors
(:func:`kernelforge.representations.packing.pack_local`).

The factorization uses emulated FP64 products if cuBLAS is 13.7 or later (see
:func:`kernelforge.cuda.linalg.oz_available`), which are much faster on GPUs with slow native FP64,
such as GeForce cards.
"""

from __future__ import annotations

import ctypes
import mmap
import threading
import time
from collections.abc import Callable, Sequence
from pathlib import Path

import numpy as np
import torch
from numpy.typing import NDArray

from kernelforge import LinAlgError
from kernelforge.cuda import _fp64
from kernelforge.cuda.kernels._radial import Radial
from kernelforge.cuda.kernels.local import LabelWeights, PackedBlocks
from kernelforge.representations.packing import PackedLocal

__all__ = ["TiledCholesky", "solve_packed"]

Block = Callable[[int, int, torch.Tensor], None]


def _available_ram() -> int:
    """Bytes this process can still allocate: free memory, or what its cgroup has left."""
    info = dict(line.split(":") for line in Path("/proc/meminfo").read_text().splitlines())
    free = int(info["MemAvailable"].split()[0]) * 1024
    try:
        name = Path("/proc/self/cgroup").read_text().split("::", 1)[1].strip().lstrip("/")
        group = Path("/sys/fs/cgroup") / name
        for g in (group, *group.parents):
            if not (g / "memory.max").exists():
                continue
            limit = (g / "memory.max").read_text().strip()
            if limit != "max":
                free = min(free, int(limit) - int((g / "memory.current").read_text()))
    except (OSError, IndexError, ValueError):
        pass  # no cgroup v2
    return free


class _PinnedColumns:
    """Pinned host buffers, prepared in order by a background thread because pinning is slow.

    Not ``pin_memory=True``: PyTorch rounds such blocks up and keeps them after use.
    """

    def __init__(self, elements: Sequence[int]) -> None:
        self._maps: list[mmap.mmap] = []
        self._tensors: list[torch.Tensor] = []
        self._ready = [threading.Event() for _ in elements]
        self._error: str | None = None
        self._stop = False
        # the runtime PyTorch has loaded; unlike torch.cuda.cudart(), ctypes releases the GIL
        self._cudart = ctypes.CDLL(f"libcudart.so.{torch.version.cuda.split('.')[0]}")
        self._elements = list(elements)
        self._device = torch.cuda.current_device()
        self._thread = threading.Thread(target=self._pin, daemon=True)
        self._thread.start()

    def _pin(self) -> None:
        try:
            torch.cuda.set_device(self._device)
            for n, ready in zip(self._elements, self._ready, strict=True):
                if self._stop:
                    break
                m = mmap.mmap(-1, n * 8, flags=mmap.MAP_PRIVATE | mmap.MAP_ANONYMOUS)
                m.madvise(mmap.MADV_HUGEPAGE)
                t = torch.from_numpy(np.frombuffer(m, dtype=np.float64))
                code = self._cudart.cudaHostRegister(
                    ctypes.c_void_p(t.data_ptr()), ctypes.c_size_t(n * 8), 0
                )
                if code != 0:
                    self._error = (
                        f"could not pin {n * 8 / 1e9:.1f} GB of host memory (CUDA error {code})"
                    )
                    break
                self._maps.append(m)
                self._tensors.append(t)
                ready.set()
        except Exception as err:  # noqa: BLE001 - reported by the thread that waits
            self._error = f"preparing host memory failed: {err!r}"
        finally:
            for ready in self._ready:  # never leave the other thread waiting
                ready.set()

    def __getitem__(self, j: int) -> torch.Tensor:
        self._ready[j].wait()
        if self._error is not None:
            raise RuntimeError(self._error)
        return self._tensors[j]

    def close(self) -> None:
        self._stop = True
        self._thread.join()
        for t in self._tensors:
            self._cudart.cudaHostUnregister(ctypes.c_void_p(t.data_ptr()))
        self._tensors, self._maps = [], []


class TiledCholesky:
    """Factor ``A + diag(l2) = L L^T`` with A given block by block; then :meth:`solve`.

    A is never stored. Its factor lives in pinned host memory as square tiles (lower triangle
    only), and the GPU holds one block column at a time. Left-looking, for block column j::

        A[i, j] = block(i, j)                                  for i >= j
        A[i, j] -= L[i, k] @ L[j, k].T                         for k < j, tiles streamed in
        L[j, j] = cholesky(A[j, j]),  L[i, j] = A[i, j] L[j, j]^-T,  sent to the host

    Use it as a context manager, or call :meth:`close`, to free the host memory.

    Parameters
    ----------
    sizes : sequence of int
        Number of rows of each block row; the blocks of A are ``sizes[i] x sizes[j]``.
    block : callable
        ``block(i, j, out)`` writes block (i, j), ``i >= j``, into the float64 CUDA tensor ``out``,
        which holds arbitrary values. Only the lower triangle of diagonal blocks is used.
    l2 : float or torch.Tensor, shape (sum(sizes),)
        Added to the diagonal.
    mantissa_bits : int, default 0
        Precision of the emulated FP64 products: 0 = automatic; a fixed number, e.g. 55,
        is faster but only accurate for well-scaled matrices.
    margin_bytes : int, default 2 GiB
        Host memory to leave free.

    Raises
    ------
    kernelforge.LinAlgError
        If the matrix is not positive definite; ``args[1]`` is the (0-based) row.
    MemoryError
        If the factor does not fit in host memory.

    Attributes
    ----------
    times : dict
        Seconds per stage: ``block``, ``update``, ``factor``, ``wait`` (host memory), ``total``.
    """

    def __init__(
        self,
        sizes: Sequence[int],
        block: Block,
        *,
        l2: float | torch.Tensor = 0.0,
        mantissa_bits: int = 0,
        margin_bytes: int = 2 << 30,
    ) -> None:
        self.sizes = [int(s) for s in sizes]
        if not self.sizes or min(self.sizes) <= 0:
            msg = "sizes must be positive"
            raise ValueError(msg)
        self.start = np.concatenate([[0], np.cumsum(self.sizes)]).tolist()
        self.n, self.bits = self.start[-1], int(mantissa_bits)
        diagonal = torch.as_tensor(l2, dtype=torch.float64, device="cuda")
        if diagonal.dim() > 0 and diagonal.shape != (self.n,):
            msg = f"l2 must be a number or have shape ({self.n},), got {tuple(diagonal.shape)}"
            raise ValueError(msg)
        elements = [(self.n - r) * c for r, c in zip(self.start, self.sizes, strict=False)]
        self.bytes = 8 * sum(elements)
        free = _available_ram()
        if free < self.bytes + margin_bytes:
            msg = (
                f"the factor of {self.n} rows needs {self.bytes / 1e9:.1f} GB of host memory, "
                f"{free / 1e9:.1f} GB is available"
            )
            raise MemoryError(msg)
        self.times = dict.fromkeys(("block", "update", "factor", "wait", "total"), 0.0)
        self._time = 0.0
        self._copy = torch.cuda.Stream()
        self._host = _PinnedColumns(elements)
        try:
            self._factor(block, diagonal.expand(self.n))
        except BaseException:
            self.close()
            raise

    def __enter__(self) -> TiledCholesky:
        return self

    def __exit__(self, *exc: object) -> None:
        self.close()

    def close(self) -> None:
        """Free the host memory."""
        torch.cuda.synchronize()
        self._host.close()

    # ------------------------------------------------------------------ helpers
    def _tile(self, i: int, k: int) -> torch.Tensor:
        """Host tile (i, k), a contiguous row-major matrix."""
        c, r0 = self.sizes[k], self.start[i] - self.start[k]
        return self._host[k][r0 * c : (r0 + self.sizes[i]) * c].view(self.sizes[i], c)

    def _load(self, i: int, k: int, buffer: torch.Tensor) -> tuple[torch.Tensor, torch.cuda.Event]:
        """Start copying host tile (i, k) into ``buffer``, once issued work has finished with it."""
        src = self._tile(i, k)
        dst = buffer[: src.numel()].view(src.shape)
        self._copy.wait_event(torch.cuda.current_stream().record_event())
        with torch.cuda.stream(self._copy):
            dst.copy_(src, non_blocking=True)
            return dst, self._copy.record_event()

    def _store(self, src: torch.Tensor, i: int, k: int) -> torch.cuda.Event:
        """Start copying a finished tile to the host."""
        self._copy.wait_event(torch.cuda.current_stream().record_event())
        with torch.cuda.stream(self._copy):
            self._tile(i, k).copy_(src, non_blocking=True)
            return self._copy.record_event()

    def _clock(self, name: str | None = None) -> None:
        torch.cuda.current_stream().synchronize()
        now = time.perf_counter()
        if name is not None:
            self.times[name] += now - self._time
        self._time = now

    # ------------------------------------------------------------------ factorization
    @torch.no_grad()
    def _factor(self, block: Block, l2: torch.Tensor) -> None:
        nt, top = len(self.sizes), max(self.sizes)
        t0 = time.perf_counter()
        memory = torch.empty(self.n * top, dtype=torch.float64, device="cuda")
        buffers = _TileBuffers(top)
        stored: dict[int, torch.cuda.Event] = {}  # copies that still read the block column
        main = torch.cuda.current_stream()
        for j, c in enumerate(self.sizes):
            self._clock()
            base = self.start[j]
            panel = memory[: (self.n - base) * c].view(-1, c)
            tiles = {
                i: panel[self.start[i] - base : self.start[i + 1] - base] for i in range(j, nt)
            }
            for event in stored.values():  # the panel is reused: wait for all of its copies
                main.wait_event(event)
            for i, out in tiles.items():
                block(i, j, out)
            tiles[j].diagonal().add_(l2[base : base + c])
            self._clock("block")

            self._update(j, tiles, buffers)
            self._clock("update")

            info = _fp64.cholesky(tiles[j], self.bits)
            if info:
                msg = f"the leading minor of order {base + info} is not positive definite"
                raise LinAlgError(msg, base + info - 1)
            if j + 1 < nt:
                # X L^T = A, i.e. L X^T = A^T
                _fp64.solve_triangular(tiles[j], panel[c:].T, self.bits)
            self._clock("factor")
            _ = self._host[j]  # may still be being pinned
            self._clock("wait")
            stored = {i: self._store(t, i, j) for i, t in tiles.items()}
        self._copy.synchronize()
        self.times["total"] = time.perf_counter() - t0

    def _update(self, j: int, tiles: dict[int, torch.Tensor], buffers: _TileBuffers) -> None:
        """Subtract the products with all previous block columns, loading one tile ahead."""
        steps = [(i, k) for k in range(j) for i in tiles]
        if not steps:
            return
        main = torch.cuda.current_stream()

        def load(s: int) -> tuple[torch.Tensor, torch.cuda.Event]:
            i, k = steps[s]
            return self._load(i, k, buffers.row[k % 2] if i == j else buffers.rest[s % 2])

        ahead, row_tile = load(0), buffers.row[0]
        for s, (i, _) in enumerate(steps):
            tile, event = ahead
            if s + 1 < len(steps):
                ahead = load(s + 1)
            main.wait_event(event)
            if i == j:
                row_tile = tile
                _fp64.subtract_gram(tiles[j], tile, self.bits)
            else:
                _fp64.subtract_product(tiles[i], tile, row_tile, self.bits)

    # ------------------------------------------------------------------ solve
    @torch.no_grad()
    def solve(self, B: torch.Tensor) -> torch.Tensor:
        """Solution X of ``(A + diag(l2)) X = B``, for B of shape (n,) or (n, nrhs)."""
        if B.shape[0] != self.n or B.dtype != torch.float64 or not B.is_cuda:
            msg = f"B must be a float64 CUDA tensor with {self.n} rows"
            raise ValueError(msg)
        X = B.clone().view(self.n, -1)
        nt, main = len(self.sizes), torch.cuda.current_stream()
        part = [X[a:b] for a, b in zip(self.start, self.start[1:], strict=False)]
        buffers = torch.empty((2, max(self.sizes) ** 2), dtype=torch.float64, device="cuda")
        forward = [(i, j) for j in range(nt) for i in range(j, nt)]
        for steps, back in ((forward, False), (forward[::-1], True)):
            ahead = self._load(*steps[0], buffers[0])
            for s, (i, j) in enumerate(steps):
                tile, event = ahead
                if s + 1 < len(steps):
                    ahead = self._load(*steps[s + 1], buffers[(s + 1) % 2])
                main.wait_event(event)
                if i == j:
                    _fp64.solve_triangular(tile, part[j], self.bits, trans=back)
                elif back:
                    _fp64.subtract_product(part[j], tile.T, part[i].T, self.bits)
                else:
                    _fp64.subtract_product(part[i], tile, part[j].T, self.bits)
        return X.view(B.shape)


class _TileBuffers:
    """Device memory for the tiles of row j and of the rows below: one in use, one loading."""

    def __init__(self, top: int) -> None:
        self.row = torch.empty((2, top * top), dtype=torch.float64, device="cuda")
        self.rest = torch.empty((2, top * top), dtype=torch.float64, device="cuda")


def solve_packed(
    packed: PackedLocal,
    y: NDArray[np.float64],
    *,
    sigma: float,
    l2: float,
    l2_energy: float | None = None,
    radial: Radial = "gaussian",
    label_weights: LabelWeights | None = None,
    tile_rows: int = 4096,
    mantissa_bits: int = 55,
) -> NDArray[np.float64]:
    """Train on packed local descriptors: the weights ``(K + l2 I)^-1 y``.

    The kernel is built and factored in blocks, so only the factor must fit in host memory:
    ``4 m^2`` bytes for ``m`` labels, e.g. 18 GB for 67,000 and 48 GB for 110,000. The descriptors
    may be memory-mapped files.

    Parameters
    ----------
    packed : PackedLocal
        Training set from :func:`~kernelforge.representations.packing.pack_local`: Cartesian or
        projected derivatives, or none to train on energies.
    y : ndarray, shape (n + sum(D),)
        Labels ``[E; dY]``: energies, then gradients ``dY = -F`` along the packed directions.
    sigma, radial, label_weights
        As in :class:`~kernelforge.cuda.kernels.local.PackedBlocks`.
    l2 : float
        Added to the diagonal.
    l2_energy : float, optional
        Separate value for the energies; ``l2`` if omitted.
    tile_rows : int, default 4096
        Approximate rows of a block; the GPU holds a block column, ``8 m tile_rows`` bytes.
    mantissa_bits : int, default 55
        Precision of the emulated FP64 products; 0 = native FP64 for the kernel and automatic
        precision for the factorization.

    Returns
    -------
    alpha : ndarray, shape (n + sum(D),)
        In the order of ``y``.

    Raises
    ------
    kernelforge.LinAlgError
        If the regularised kernel is not positive definite.
    MemoryError
        If the factor does not fit in host memory.
    """
    n = len(packed.N)
    size = n + int(packed.D.sum(dtype=np.int64))
    if y.shape != (size,):
        msg = f"y must have shape ({size},), got {y.shape}"
        raise ValueError(msg)
    blocks = PackedBlocks(
        packed,
        sigma=sigma,
        radial=radial,
        label_weights=label_weights,
        tile_rows=tile_rows,
        mantissa_bits=mantissa_bits,
    )
    diagonal = np.full(size, float(l2))
    diagonal[:n] = l2 if l2_energy is None else l2_energy

    def device(a: NDArray[np.float64]) -> torch.Tensor:
        return torch.from_numpy(blocks.group(a)).cuda()

    with TiledCholesky(
        blocks.sizes, blocks, l2=device(diagonal), mantissa_bits=mantissa_bits
    ) as factor:
        alpha = factor.solve(device(y))
    return blocks.ungroup(alpha.cpu().numpy())
