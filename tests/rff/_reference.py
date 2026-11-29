"""Pure-NumPy reference implementations the RFF tests compare against."""

import numpy as np


def rff_features_numpy(X: np.ndarray, W: np.ndarray, b: np.ndarray) -> np.ndarray:
    """Reference: Z = sqrt(2/D) * cos(X @ W + b)."""
    D = b.shape[0]
    return np.sqrt(2.0 / D) * np.cos(X @ W + b)


def rff_features_elemental_numpy(
    X: np.ndarray,
    Q: list[np.ndarray],
    W: np.ndarray,
    b: np.ndarray,
) -> np.ndarray:
    """Reference implementation: element-stratified RFF with per-molecule sum.

    X: (nmol, max_atoms, rep_size)
    Q: list of nmol int arrays, 0-indexed element indices
    W: (nelements, rep_size, D)
    b: (nelements, D)
    """
    nmol = X.shape[0]
    nelements, _, D = W.shape
    norm = np.sqrt(2.0 / D)

    LZ = np.zeros((nmol, D))

    for e in range(nelements):
        # Gather all atoms of element e
        rows = []
        mol_indices = []
        for i in range(nmol):
            natoms = len(Q[i])
            for j in range(natoms):
                if Q[i][j] == e:
                    rows.append(X[i, j, :])
                    mol_indices.append(i)

        if len(rows) == 0:
            continue

        Xsort = np.array(rows)  # (total_e, rep_size)
        Ze = norm * np.cos(Xsort @ W[e] + b[e])  # (total_e, D)

        for k, mol_idx in enumerate(mol_indices):
            LZ[mol_idx] += Ze[k]

    return LZ


def rff_gradient_numpy(
    X: np.ndarray,
    dX: np.ndarray,
    W: np.ndarray,
    b: np.ndarray,
) -> np.ndarray:
    """Reference: G[d, i*ncoords+g] = -sqrt(2/D) * sin(z[d]) * (W^T @ dX[i].T)_{d,g}.

    X:  (N, rep_size)
    dX: (N, ncoords, rep_size)
    W:  (rep_size, D)
    b:  (D,)
    Returns G: (D, N*ncoords)
    """
    N, _rep_size = X.shape
    D = b.shape[0]
    ncoords = dX.shape[1]
    norm = -np.sqrt(2.0 / D)

    G = np.zeros((D, N * ncoords))
    for i in range(N):
        z_i = X[i] @ W + b  # (D,)
        # dg[d, r] = sin(z_i[d]) * norm * W[r, d]
        dg = norm * np.sin(z_i)[:, None] * W.T  # (D, rep_size)
        # G[:, i*ncoords:(i+1)*ncoords] = dg @ dX[i].T
        G[:, i * ncoords : (i + 1) * ncoords] = dg @ dX[i].T
    return G


def rfp_to_full_np(rfp: np.ndarray, D: int) -> np.ndarray:
    """Simpler unpacking: iterate over (i,j) with i<=j."""
    k = D // 2
    stride = D + 1 if D % 2 == 0 else D
    out = np.zeros((D, D))
    for i in range(D):
        for j in range(i, D):
            if j >= k:
                packed_idx = (j - k) * stride + i
            else:
                packed_idx = i * stride + (j + k + 1)
            out[i, j] = rfp[packed_idx]
            out[j, i] = rfp[packed_idx]
    return out
