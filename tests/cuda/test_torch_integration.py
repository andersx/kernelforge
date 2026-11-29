"""How the CUDA extensions behave as PyTorch citizens: streams, memory, devices, errors."""

from __future__ import annotations

from collections.abc import Callable
from typing import Any

import pytest

torch = pytest.importorskip("torch")

pytestmark = pytest.mark.cuda


def _inputs(device: str = "cuda") -> dict[str, Any]:
    g = torch.Generator(device="cpu").manual_seed(0)
    R = torch.randn(6, 5, 3, generator=g, dtype=torch.float32) * 1.5
    return {
        "X": torch.randn(64, 20, generator=g).to(device),
        "R": R.to(device),
        "Z": torch.tensor([[8, 1, 1, 6, 1]] * 6, dtype=torch.int32, device=device),
    }


def _matvec_args(d: dict[str, Any]) -> tuple[Any, ...]:
    X = d["X"]
    n, M, D = X.shape[0], X.shape[1], 6
    dX = torch.ones(n, D, M, device=X.device) * 0.01
    return X[:8].contiguous(), dX[:8].contiguous(), X, torch.ones(n, device=X.device), X * 0.1


def _calls() -> dict[str, Callable[[dict[str, Any]], Any]]:
    from kernelforge.cuda.kernels import global_
    from kernelforge.cuda.representations import fchl19, invdist

    return {
        "global.kernel_symm_rfp": lambda d: global_.kernel_symm_rfp(d["X"], sigma=2.0),
        "global.kernel_full_matvec": lambda d: global_.kernel_full_matvec(
            *_matvec_args(d), sigma=2.0
        ),
        "invdist.generate": lambda d: invdist.generate(d["R"]),
        "fchl19.generate": lambda d: fchl19.generate(d["R"], d["Z"], elements=[1, 6, 8]),
    }


def _first(out: Any) -> Any:
    return out[0] if isinstance(out, tuple) else out


@pytest.mark.parametrize("name", list(_calls()))
def test_side_stream_matches_default_stream(name: str) -> None:
    fn, d = _calls()[name], _inputs()
    ref = _first(fn(d)).clone()
    side = torch.cuda.Stream()
    side.wait_stream(torch.cuda.current_stream())
    with torch.cuda.stream(side):
        out = _first(fn(d))
    side.synchronize()
    torch.testing.assert_close(out, ref, rtol=1e-5, atol=1e-6)


@pytest.mark.parametrize("name", list(_calls()))
def test_cuda_graph_capture_and_replay(name: str) -> None:
    """Calls are capturable: no host syncs or raw allocations, all on the current stream."""
    fn, static = _calls()[name], _inputs()
    side = torch.cuda.Stream()
    side.wait_stream(torch.cuda.current_stream())
    with torch.cuda.stream(side):  # warm up outside the graph (lazy init, workspaces)
        for _ in range(2):
            fn(static)
    torch.cuda.current_stream().wait_stream(side)

    graph = torch.cuda.CUDAGraph()
    with torch.cuda.graph(graph):
        out = _first(fn(static))

    g = torch.Generator(device="cpu").manual_seed(1)
    fresh = {
        k: v + 0.05 * torch.randn(v.shape, generator=g).to(v.device) if v.is_floating_point() else v
        for k, v in static.items()
    }
    for k, v in fresh.items():
        static[k].copy_(v)
    graph.replay()
    torch.cuda.synchronize()
    torch.testing.assert_close(out, _first(fn(fresh)), rtol=1e-5, atol=1e-6)


@pytest.mark.parametrize("name", list(_calls()))
def test_no_memory_growth(name: str) -> None:
    fn, d = _calls()[name], _inputs()
    fn(d)  # warm caches / workspaces
    torch.cuda.synchronize()
    baseline = torch.cuda.memory_allocated()
    for _ in range(5):
        fn(d)
    torch.cuda.synchronize()
    assert torch.cuda.memory_allocated() == baseline


def test_bad_input_raises_value_error_and_process_survives() -> None:
    from kernelforge.cuda.kernels import global_

    X = _inputs()["X"]
    with pytest.raises(ValueError, match="CUDA tensor"):
        global_.kernel_symm_rfp(X.cpu(), sigma=2.0)
    with pytest.raises(ValueError, match="contiguous"):
        global_.kernel_symm_rfp(X.t().contiguous().t(), sigma=2.0)
    with pytest.raises(ValueError, match="float32"):
        global_.kernel_symm_rfp(X.double(), sigma=2.0)
    assert global_.kernel_symm_rfp(X, sigma=2.0).is_cuda  # still usable


needs_two_gpus = pytest.mark.skipif(
    not torch.cuda.is_available() or torch.cuda.device_count() < 2, reason="needs 2 GPUs"
)


@needs_two_gpus
@pytest.mark.parametrize("name", list(_calls()))
def test_output_on_input_device(name: str) -> None:
    out = _first(_calls()[name](_inputs("cuda:1")))
    assert out.device == torch.device("cuda:1")


@needs_two_gpus
def test_mixed_devices_raise_value_error() -> None:
    from kernelforge.cuda.kernels import global_

    args = list(_matvec_args(_inputs("cuda:0")))
    args[2] = args[2].to("cuda:1")
    with pytest.raises(ValueError, match="device"):
        global_.kernel_full_matvec(*args, sigma=2.0)
