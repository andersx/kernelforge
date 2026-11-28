"""FCHL19 (FCHL-ACSF) atom-centred descriptors, used with the local kernels.

``generate`` / ``generate_with_gradients`` take one molecule (``R (n_atoms, 3)``,
``Z (n_atoms,)``). Besides the standard FCHL19 basis (the default), alternative two-
and three-body basis families can be selected with ``two_body_type`` /
``three_body_type`` (formerly the separate ``fchl19v2`` module).
"""

from kernelforge._ext.fchl19_repr import generate, generate_with_gradients, rep_size

__all__ = ["generate", "generate_with_gradients", "rep_size"]
