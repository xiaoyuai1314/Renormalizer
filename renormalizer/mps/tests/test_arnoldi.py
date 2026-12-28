import numpy as np
import pytest
from scipy.linalg import expm

from renormalizer import BasisHalfSpin, Model, Mpo, Mps, Op
from renormalizer.lib import expm_arnoldi
from renormalizer.utils import EvolveConfig, EvolveMethod


def test_recursive_arnoldi():
    rng = np.random.default_rng(21)
    A = rng.normal(size=(9, 9)) + 1j * rng.normal(size=(9, 9))
    x = rng.normal(size=9)
    calls = []

    def action(v):
        calls.append(1)
        return A @ v

    y, count = expm_arnoldi(action, -0.05j, x, m=6, tol=1e-10)
    assert count == len(calls) > 6
    np.testing.assert_allclose(y, expm(-0.05j * A) @ x, rtol=1e-9, atol=1e-11)
    with pytest.raises(RuntimeError):
        expm_arnoldi(action, -0.05j, x, m=2, max_depth=0)


def test_arnoldi_special_cases():
    x = np.arange(4.)
    for v, z in [(x, 0), (x * 0, -1j)]:
        y, count = expm_arnoldi(lambda w: w, z, v)
        assert count == 0
        np.testing.assert_array_equal(y, v)
    y, count = expm_arnoldi(lambda w: 2j * w, -0.1j, x)
    assert count == 1
    np.testing.assert_allclose(y, np.exp(0.2) * x)


@pytest.mark.parametrize("method", [EvolveMethod.tdvp_ps, EvolveMethod.tdvp_ps2])
@pytest.mark.parametrize("dt", [0.04, -0.04j])
def test_nonhermitian_sweep(method, dt):
    # On-site fields preserve product rank, isolating the signed sweep updates.
    model = Model([BasisHalfSpin(i) for i in range(3)], [])
    terms = [Op("X", i, 0.7) for i in range(3)] + [Op("Z", 1, -0.3j)]
    mpo = Mpo(model, terms)
    psi = Mps.hartree_product_state(model, {i: [1., 0.] for i in range(3)})
    expected = expm(-1j * dt * mpo.todense()) @ psi.todense().ravel()
    psi.evolve_config = EvolveConfig(method, ivp_solver="arnoldi")
    out = psi.evolve(mpo, dt, normalize=False)
    np.testing.assert_allclose(out.todense().ravel(), expected, atol=1e-10, rtol=1e-10)


@pytest.mark.parametrize("method", [EvolveMethod.tdvp_ps, EvolveMethod.tdvp_ps2])
def test_interacting_full_rank(method):
    model = Model([BasisHalfSpin(0), BasisHalfSpin(1)], [])
    mpo = Mpo(model, [Op("X X", [0, 1], 0.6), Op("Z", 0, -0.2j), Op("X", 1)])
    x = np.array([1., 0.3j, 0.2, -0.4j])
    x /= np.linalg.norm(x)
    psi = Mps.from_dense(model, x)
    psi.evolve_config = EvolveConfig(method, ivp_solver="arnoldi")
    for _ in range(3):
        psi = psi.evolve(mpo, 0.03, normalize=False)
    expected = expm(-0.09j * mpo.todense()) @ x
    np.testing.assert_allclose(psi.todense().ravel(), expected, atol=1e-10, rtol=1e-10)
