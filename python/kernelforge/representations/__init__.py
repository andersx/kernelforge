"""Molecular descriptors.

* :mod:`kernelforge.representations.fchl19` — FCHL19 atom-centred descriptors (local kernels)
* :mod:`kernelforge.representations.fchl18` — FCHL18 neighbour lists (FCHL18 kernels)
* :mod:`kernelforge.representations.invdist` — inverse-distance descriptors (global kernels)
* :mod:`kernelforge.representations.packing` — unpadded, optionally projected derivatives
"""

from kernelforge.representations import fchl18, fchl19, invdist, packing

__all__ = ["fchl18", "fchl19", "invdist", "packing"]
