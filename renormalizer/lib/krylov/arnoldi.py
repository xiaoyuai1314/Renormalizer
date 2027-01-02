"""Matrix-free exponential action for non-Hermitian local TDVP generators."""
import numpy as np
from scipy.linalg import expm, norm


def expm_arnoldi(Afunc, dt, vstart, m=30, tol=1e-12, max_depth=10, *, xp=np):
    """Return exp(dt*A) vstart and total matvecs, including rejected trials.

    dt already includes the integration sign and phase. The endpoint defect
    is a local indicator, not a global error bound for non-normal matrices.
    Substeps reuse the same linear operator. No normalization is applied.
    """
    if xp is not np:
        vstart = xp.asarray(vstart)
    if not isinstance(vstart, xp.ndarray):
        raise TypeError("Arnoldi requires an array vector")
    if vstart.ndim != 1 or not vstart.size:
        raise ValueError("vstart must be a nonempty vector")
    if not isinstance(m, (int, np.integer)) or m < 1:
        raise ValueError("m must be a positive integer")
    if not isinstance(max_depth, (int, np.integer)) or max_depth < 0:
        raise ValueError("max_depth must be a nonnegative integer")
    if not np.isfinite(dt) or not np.isfinite(tol) or tol <= 0:
        raise ValueError("expected finite dt and positive finite tolerance")

    n = vstart.size
    m = min(m, n)
    calls = 0

    def advance(v, step, eps, depth):
        nonlocal calls
        beta = norm(v) if xp is np else float(xp.linalg.norm(v))
        if not np.isfinite(beta):
            raise FloatingPointError("nonfinite Arnoldi input norm")
        if beta == 0 or step == 0:
            return v.copy()
        V = xp.empty((n, m), dtype=complex, order="F")
        H = np.zeros((m, m), dtype=complex)
        V[:, 0] = v / beta
        for j in range(m):
            k = j + 1
            Q = V[:, :k]
            w = xp.array(Afunc(V[:, j]), dtype=complex, copy=True)
            calls += 1
            if w.shape != v.shape:
                raise ValueError("Afunc must preserve the vector shape")
            # Accumulate both projection passes on device before reading H.
            col = xp.zeros(k + 1, dtype=complex) if xp is not np else None
            for _ in range(2):
                c = Q.conj().T @ w
                if xp is np:
                    H[:k, j] += c
                else:
                    col[:k] += c
                w -= Q @ c
            if xp is np:
                b = norm(w)
            else:
                col[k] = xp.linalg.norm(w)
                host = xp.asnumpy(col)
                H[:k, j] = host[:k]
                b = host[k].real
                if not np.isfinite(host).all():
                    raise FloatingPointError("nonfinite Arnoldi projection")
            f = expm(step * H[:k, :k])[:, 0]
            if not np.isfinite(f).all() or norm(f) == 0:
                raise FloatingPointError("invalid projected exponential; reduce dt")
            if k == n or b == 0 or abs(step) * b * abs(f[-1]) <= eps * norm(f):
                return beta * (Q @ xp.asarray(f))
            if k < m:
                H[k, j] = b
                V[:, k] = w / b

        if depth >= max_depth:
            raise RuntimeError("Arnoldi failed to converge; increase m or reduce dt")
        del Q, V, H
        mid = advance(v, step / 2, eps / 2, depth + 1)
        return advance(mid, step / 2, eps / 2, depth + 1)

    result = advance(vstart, dt, tol, 0)
    return result, calls
