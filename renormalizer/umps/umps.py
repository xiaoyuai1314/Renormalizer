"""Single-site uniform matrix product states with tensor axes (left, physical, right)."""

from copy import deepcopy

from renormalizer.mps.backend import backend, xp
from renormalizer.utils.configs import CompressConfig, CompressCriteria

import numpy as np
from numpy.linalg import norm
import opt_einsum as oe
from scipy.sparse.linalg import LinearOperator, eigs, gmres


def left(A, X):
    """E_L(X) = sum A_s^dagger X A_s"""
    m = oe.contract("asb,ac,csd->bd", A.conj(), X, A, optimize=True)
    return m


def right(A, X, O=None):
    """Apply the right transfer map with optional insertion O[bra, ket]."""
    ket = A if O is None else oe.contract("st,atb->asb", O, A)
    return oe.contract("asb,bc,dsc->ad", ket, X, A.conj(), optimize=True)


def left_transfer(A_bra, A_ket, X):
    """sum_s A_bra[s]^dagger X A_ket[s]"""

    return oe.contract("asb,ac,csd->bd", A_bra.conj(), X, A_ket, optimize="optimal")


def linear(fun, n):

    def matvec(x):
        X = x.reshape(n, n)
        Y = fun(X)
        y = Y.ravel()
        return y

    operator = LinearOperator(
        shape=(n * n, n * n), matvec=matvec, dtype=backend.complex_dtype
    )
    return operator


def qr_pos(X):
    """Fix the QR phases so that the diagonal of R is real and nonnegative."""
    Q, R = np.linalg.qr(X)
    phase = np.exp(1j * np.angle(np.diag(R)))
    return Q * phase, phase.conj()[:, None] * R


def left_orth(A, tol=1e-12, accelerate=True, maxiter=500):
    """Return AL, L and scale satisfying L A[s] = scale AL[s] L."""
    D, d, _ = A.shape
    L = np.eye(D, dtype=backend.complex_dtype) / np.sqrt(D)
    for _ in range(maxiter):
        LA = oe.contract("ab,bsc->asc", L, A)
        Q, R = qr_pos(LA.reshape(D * d, D))
        AL = Q.reshape(D, d, D)
        scale = norm(R)
        if scale == 0:
            raise ValueError("Cannot canonicalise a tensor with zero norm.")
        L_new = R / scale
        delta = norm(L_new - L)
        L = L_new
        if delta < tol:
            return AL, L, scale

        if accelerate and D > 1:

            def mixed(X):
                return left_transfer(AL, A, X)

            E_mix = linear(mixed, D)
            _, vectors = eigs(
                E_mix, k=1, which="LM", v0=L.ravel(), tol=max(tol / 10, delta / 10)
            )
            L_eig = vectors[:, 0].reshape(D, D)
            _, L = qr_pos(L_eig)
            L /= norm(L)

    raise RuntimeError("QR iteration did not converge")


class UniformMps:
    """Mixed canonical form assuming full Schmidt rank and a unique dominant transfer mode."""

    def __init__(self, A, tol=1e-12, accelerate=True, *, compress_config=None):
        if xp is not np or backend.is_32bits:
            raise NotImplementedError(
                "UniformMps requires the NumPy backend in 64-bit mode."
            )
        if compress_config is not None and not isinstance(
            compress_config, CompressConfig
        ):
            raise TypeError("Expected a CompressConfig instance.")
        self.compress_config = (
            deepcopy(compress_config)
            if compress_config is not None
            else CompressConfig()
        )
        A = np.asarray(A, dtype=backend.complex_dtype)
        if (
            A.ndim != 3
            or 0 in A.shape
            or A.shape[0] != A.shape[2]
            or not np.isfinite(A).all()
        ):
            raise ValueError("Expected a finite, nonempty tensor of shape (D, d, D).")
        self.chi, self.d, _ = A.shape
        self.A = A.copy()
        al, _, self.scale = left_orth(A, tol, accelerate)
        rev, Rt, _ = left_orth(al.transpose(2, 1, 0), tol, accelerate)
        ar = rev.transpose(2, 1, 0)
        U, s, Vh = np.linalg.svd(Rt.T)
        V = Vh.conj().T
        self.AL = oe.contract("ia,asb,bj->isj", U.conj().T, al, U, optimize="optimal")
        self.AR = oe.contract("ia,asb,bj->isj", Vh, ar, V, optimize="optimal")
        self.C = np.diag(s / norm(s))
        self.AC = self.AL @ self.C

    @property
    def bond_dim(self):
        return self.chi

    @classmethod
    def product_state(cls, state, **kwargs):
        v = np.asarray(state, dtype=backend.complex_dtype)
        if v.ndim != 1 or not np.isfinite(v).all() or not norm(v) > 0:
            raise ValueError("Expected a finite nonzero local state vector.")
        return cls((v / norm(v))[None, :, None], **kwargs)

    @classmethod
    def random(cls, d, bond_dim, seed=None, **kwargs):
        if d < 1 or bond_dim < 1 or (d == 1 and bond_dim > 1):
            raise ValueError("Dimensions must be positive and d=1 requires bond_dim=1.")
        rng = np.random.default_rng(seed)
        shape = (bond_dim, d, bond_dim)
        return cls(rng.normal(size=shape) + 1j * rng.normal(size=shape), **kwargs)

    def copy(self):
        return deepcopy(self)

    def canonicalise(self, tol=1e-12, accelerate=True):
        """Restore mixed canonical form in place using AL as the repeating tensor."""
        other = type(self)(
            self.AL,
            tol=tol,
            accelerate=accelerate,
            compress_config=self.compress_config,
        )
        self.__dict__.update(vars(other))
        return self

    def fixed_points(self):
        """Return the left and right fixed points of the AL transfer map."""
        return np.eye(self.chi), self.C @ self.C.conj().T

    def errors(self):
        l, r = self.fixed_points()
        return dict(
            left=norm(left(self.AL, l) - l),
            right=norm(right(self.AR, l) - l),
            center=norm(self.AC.swapaxes(0, 1) - self.C @ self.AR.swapaxes(0, 1)),
            fixed=norm(right(self.AL, r) - r),
            trace=abs(np.trace(r) - 1),
        )

    def truncate(self, k):
        """Truncate all bonds and return the new state and single-cut discarded weight."""
        if not 1 <= k <= self.chi:
            raise ValueError("k must satisfy 1 <= k <= bond_dim.")
        tail = np.sum(np.diag(self.C)[k:] ** 2)
        return type(self)(
            self.AL[:k, :, :k], compress_config=self.compress_config
        ), float(tail)

    def compress(self, config=None):
        """Return a new state and the discarded weight at one cut.

        The threshold applies to individual normalized Schmidt values.
        Both ends of a unit cell represent the same uniform bond.
        """
        cfg = deepcopy(self.compress_config if config is None else config)
        if not isinstance(cfg, CompressConfig):
            raise TypeError("Expected a CompressConfig instance.")
        if cfg.max_dims is not None or cfg.min_dims is not None:
            raise ValueError("Use scalar bond limits for a uniform MPS.")
        lower = cfg.bond_dim_min_value
        upper = (
            self.chi
            if cfg.criteria is CompressCriteria.threshold
            else cfg.bond_dim_max_value
        )
        if any(
            not isinstance(x, (int, np.integer)) or x < 1 for x in (lower, upper)
        ) or (cfg.criteria is not CompressCriteria.threshold and lower > upper):
            raise ValueError("Invalid uniform bond limits.")
        cfg.min_dims = np.full(2, lower, dtype=int)
        cfg.max_dims = np.full(2, upper, dtype=int)
        k = cfg.compute_m_trunc(np.diag(self.C), idx=0, left=True)
        if k == self.chi:
            return self.copy(), 0.0
        return self.truncate(k)

    def expectation(self, O):
        return oe.contract("asb,st,atb->", self.AC.conj(), O, self.AC)

    def correlation(self, O, P, n, connected=True):
        """Compute the correlation of O at site 0 and P at site n."""
        if n < 0:
            raise ValueError("n must be nonnegative.")
        if n == 0:
            value = self.expectation(O @ P)
        else:
            _, r = self.fixed_points()
            X = right(self.AL, r, P)
            for _ in range(n - 1):
                X = right(self.AL, X)
            value = np.trace(right(self.AL, X, O))
        if connected:
            value -= self.expectation(O) * self.expectation(P)
        return value

    def projected_solve(self, B, z=1, tol=1e-12):
        """Solve the projected transfer equation on the traceless subspace."""
        _, r = self.fixed_points()

        def op(X):
            return X - z * (right(self.AL, X) - r * np.trace(X))

        b = B - r * np.trace(B)
        x, info = gmres(linear(op, self.chi), b.ravel(), rtol=tol, atol=1e-15)
        if info:
            raise RuntimeError(f"GMRES failed to converge (info={info}).")
        return x.reshape(r.shape)

    def structure_factor(self, O, q, P=None):
        """Compute the connected structure factor with P adjointed and phase exp(-iqn)."""
        _, r = self.fixed_points()
        eye = np.eye(self.d)
        P = O if P is None else P
        a = O - self.expectation(O) * eye
        b = (P - self.expectation(P) * eye).conj().T

        def half(first, last, z):
            X = self.projected_solve(right(self.AL, r, last), z)
            return z * np.trace(right(self.AL, X, first))

        z = np.exp(-1j * q)
        return self.expectation(b @ a) + half(a, b, z) + half(b, a, z.conjugate())
