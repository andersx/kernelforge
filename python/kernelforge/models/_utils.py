"""Logging, timing and parameter-validation helpers shared by the models."""

from __future__ import annotations

import logging
import time
import typing

#: All library diagnostics go to this logger; the CLIs configure it (INFO by default,
#: DEBUG with --verbose). Libraries embedding kernelforge see nothing unless they opt in.
logger = logging.getLogger("kernelforge")


class StageTimer:
    """Log the wall time of consecutive stages at DEBUG level.

    ``timer("label")`` logs the time since the previous call (or construction). When
    DEBUG logging is off it does nothing at all, in particular it never synchronises
    the GPU, so timing costs nothing on the normal path. With ``cuda=True`` each stage
    ends with ``torch.cuda.synchronize()`` so asynchronous kernels are attributed to
    the right stage.
    """

    def __init__(self, prefix: str, *, cuda: bool = False) -> None:
        self.prefix = prefix
        self.cuda = cuda
        self.enabled = logger.isEnabledFor(logging.DEBUG)
        self._t0 = time.perf_counter()

    def __call__(self, label: str) -> None:
        if not self.enabled:
            return
        if self.cuda:
            import torch

            torch.cuda.synchronize()
        now = time.perf_counter()
        logger.debug("%s %-48s %8.2f ms", self.prefix, label, (now - self._t0) * 1e3)
        self._t0 = now


def check_choice(name: str, value: object, choices: object) -> None:
    """Raise ValueError unless *value* is one of the ``Literal`` alias *choices*."""
    allowed = typing.get_args(choices)
    if value not in allowed:
        msg = f"{name} must be one of {', '.join(map(repr, allowed))}, got {value!r}"
        raise ValueError(msg)


def check_min(name: str, value: float | None, minimum: float, *, strict: bool = False) -> None:
    """Raise ValueError unless *value* is None or ``>= minimum`` (``>`` if *strict*)."""
    if value is None:
        return
    if value < minimum or (strict and value == minimum):
        op = ">" if strict else ">="
        msg = f"{name} must be {op} {minimum}, got {value!r}"
        raise ValueError(msg)
