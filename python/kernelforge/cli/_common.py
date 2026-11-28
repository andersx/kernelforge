"""Helpers shared by the command-line tools."""

from __future__ import annotations

import argparse
import logging
import sys


def add_verbose_argument(parser: argparse.ArgumentParser) -> None:
    parser.add_argument(
        "-v",
        "--verbose",
        action="store_true",
        help="Log per-stage timings and solver details (DEBUG level).",
    )


def configure_logging(*, verbose: bool = False) -> None:
    """Send the ``kernelforge`` logger to stderr: INFO by default, DEBUG with --verbose."""
    logger = logging.getLogger("kernelforge")
    if not logger.handlers:
        handler = logging.StreamHandler(sys.stderr)
        handler.setFormatter(logging.Formatter("  %(message)s"))
        logger.addHandler(handler)
    logger.setLevel(logging.DEBUG if verbose else logging.INFO)
