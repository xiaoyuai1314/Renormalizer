import numpy as np
import pytest
from renormalizer.umps import UniformMpo

I = np.eye(2)
A = np.array([[0, 1j], [2, 0]])
B = np.diag([1.0, -1.0])


def cell():
    w = np.zeros((3, 2, 2, 3), complex)
    w[0, :, :, 0] = w[2, :, :, 2] = I
    w[1, :, :, 1] = 0.4j * I
    w[2, :, :, 1] = A
    w[1, :, :, 0] = B
    return w


def test_channels():
    w = cell()
    mpo = UniformMpo(w)
    w.fill(0)
    assert mpo.bond_dim == 3 and not mpo.W.flags.writeable
    np.testing.assert_allclose(mpo.dense(1), 0)
    np.testing.assert_allclose(mpo.dense(2), np.kron(A, B))
    ab = np.kron(A, B)
    np.testing.assert_allclose(
        mpo.dense(3), np.kron(ab, I) + np.kron(I, ab) + 0.4j * np.kron(np.kron(A, I), B)
    )


@pytest.mark.parametrize("a,b,block", [(0, 1, I), (1, 1, B), (1, 1, I), (2, 2, 2 * I)])
def test_invalid_channel(a, b, block):
    w = cell()
    w[a, :, :, b] = block
    with pytest.raises(ValueError):
        UniformMpo(w)


def test_onsite():
    w = cell()
    w[2, :, :, 0] = A
    np.testing.assert_allclose(
        UniformMpo(w).dense(2), np.kron(A, I) + np.kron(I, A) + np.kron(A, B)
    )
