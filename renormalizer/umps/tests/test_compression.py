import numpy as np
import pytest
from renormalizer.utils.configs import CompressConfig, CompressCriteria
from renormalizer.umps import UniformMps


@pytest.mark.parametrize("mode", ["fixed", "threshold", "both"])
def test_compression(mode):
    u = UniformMps.random(2, 4, seed=21)
    s = np.diag(u.C)
    cfg = CompressConfig(
        criteria=getattr(CompressCriteria, mode),
        threshold=float((s[1] + s[2]) / 2),
        max_bonddim=3,
    )
    u.compress_config = cfg
    u.canonicalise()
    v, tail = u.compress()
    k = 3 if mode == "fixed" else 2
    assert v.chi == k and u.chi == 4
    assert np.isclose(tail, np.sum(np.diag(u.C)[k:] ** 2))
    assert max(v.errors().values()) < 1e-10
    assert cfg.max_dims is None and v.compress_config.criteria == cfg.criteria
    assert v.compress_config is not u.compress_config


def test_no_truncation():
    u = UniformMps.product_state([1, 1j])
    v, w = u.compress()
    assert v.chi == 1 and w == 0 and v is not u


def test_override():
    cfg = CompressConfig(criteria=CompressCriteria.fixed, max_bonddim=2)
    u = UniformMps.random(2, 4, seed=21, compress_config=cfg)
    cfg.bond_dim_max_value = 1
    v, _ = u.compress(cfg)
    assert v.chi == 1 and u.compress_config.bond_dim_max_value == 2
