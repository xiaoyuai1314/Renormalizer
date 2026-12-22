"""Single-site uniform Hamiltonian MPOs."""

import numpy as np
from renormalizer.mps.backend import backend, xp


class UniformMpo:
    """Lower triangular MPO with axes (left, output, input, right)."""

    def __init__(self, W):
        if xp is not np or backend.is_32bits:
            raise NotImplementedError("UniformMpo requires NumPy in 64-bit mode.")
        w = np.array(W, dtype=backend.complex_dtype, copy=True)
        if w.ndim != 4 or w.shape != w.shape[::-1] or not np.isfinite(w).all():
            raise ValueError("Expected a finite tensor of shape (Dw, d, d, Dw).")
        self.Dw, self.d = w.shape[:2]
        if self.Dw < 2 or self.d < 1:
            raise ValueError("Dw >= 2, d >= 1")
        eye = np.eye(self.d)
        lam = []
        for a in range(self.Dw):
            if np.any(w[a, :, :, a + 1 :]):
                raise ValueError("The MPO must be lower triangular.")
            block = w[a, :, :, a]
            z = block[0, 0]
            if not np.array_equal(block, z * eye):
                raise ValueError(
                    "Diagonal blocks must be scalar multiples of the identity."
                )
            if a in (0, self.Dw - 1):
                if z != 1:
                    raise ValueError(
                        "Both endpoint diagonal blocks must be identities."
                    )
            elif abs(z) >= 1:
                raise ValueError("Interior channels require abs(lambda) < 1.")
            lam.append(z)
        w.flags.writeable = False
        self.W = w
        self.lam = tuple(lam)
        self.blocks = tuple(
            (a, b, w[a, :, :, b])
            for a in range(self.Dw)
            for b in range(a + 1)
            if w[a, :, :, b].any()
        )

    @property
    def bond_dim(self):
        return self.Dw

    def dense(self, n):
        """Contract the last row to the first column on a short open chain."""
        if isinstance(n, bool) or not isinstance(n, (int, np.integer)) or n < 1:
            raise ValueError("Expected a positive integer length.")
        row = {self.Dw - 1: np.ones((1, 1))}
        for _ in range(n):
            out = {}
            for a, b, O in self.blocks:
                if a in row:
                    out[b] = out.get(b, 0) + np.kron(row[a], O)
            row = out
        if 0 in row:
            return row[0]
        return np.zeros((self.d**n,) * 2, complex)
