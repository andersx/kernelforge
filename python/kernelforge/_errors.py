"""Exception types shared by all kernelforge extension modules."""


class LinAlgError(RuntimeError):
    """A linear-algebra routine failed numerically (e.g. a matrix is not positive definite)."""
