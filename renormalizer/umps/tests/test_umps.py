import numpy as np
import unittest
from renormalizer.umps import UniformMps


def test_product():
    u = UniformMps.product_state([1, 1])
    assert u.bond_dim == 1
    assert abs(u.expectation(np.array([[0, 1], [1, 0]])) - 1) < 1e-12
    assert max(u.errors().values()) < 1e-11


def test_complex():
    u = UniformMps.product_state([1, 1j])
    Y = np.array([[0, -1j], [1j, 0]])
    assert abs(u.expectation(Y) - 1) < 1e-12
    assert abs(u.correlation(Y, Y, 2)) < 1e-12


def test_random():
    u = UniformMps.random(2, 4, seed=21)
    assert max(u.errors().values()) < 1e-10
    v = u.copy()
    v.AL *= 2
    assert not np.shares_memory(u.AL, v.AL)
    v.canonicalise()
    assert max(v.errors().values()) < 1e-10
    Z = np.diag([1.0, -1.0])
    assert abs(u.expectation(Z) - v.expectation(Z)) < 1e-10


def test_invalid():
    with unittest.TestCase().assertRaises(ValueError):
        UniformMps.product_state([0, 0])
