import math, sys
from pathlib import Path
import numpy as np
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
import core


def test_uniform_density_gives_Q22_times_area():
    # uniform probability density on n unit squares: int sqrt f = n / sqrt(n) = sqrt(n)
    n = 400
    a = np.ones(n)
    I = core.zador_integral(a, M=a.sum())
    assert math.isclose(core.zador_L(I), core.Q22 * n, rel_tol=1e-12)


def test_aggregation_of_uniform_grid_is_invariant():
    g = np.ones((16, 16))
    base = core.zador_L(core.zador_integral(g.ravel(), g.sum()))
    for k in (1, 2, 4, 8):
        assert math.isclose(core.aggregated_zador_L(g, g.sum(), k), base, rel_tol=1e-12)


def test_aggregation_increases_L_for_uneven_density():
    rng = np.random.default_rng(0)
    g = rng.lognormal(size=(16, 16))
    Ls = [core.aggregated_zador_L(g, g.sum(), k) for k in (1, 2, 4, 8)]
    assert all(x < y for x, y in zip(Ls, Ls[1:]))     # Jensen: sqrt is concave


def test_aggregation_k1_matches_direct():
    rng = np.random.default_rng(1)
    g = rng.lognormal(size=(10, 13))
    direct = core.zador_L(core.zador_integral(g.ravel(), g.sum()))
    assert math.isclose(core.aggregated_zador_L(g, g.sum(), 1), direct, rel_tol=1e-12)


def test_construction_limit_and_lower_bound():
    # synthetic city: 2000 squares, a_s lognormal, 3000 links of length ~0.5 km
    rng = np.random.default_rng(2)
    n = 2000
    a = rng.lognormal(mean=1.0, sigma=0.8, size=n)
    Ls = rng.uniform(0.05, 1.2, size=3000)
    E = rng.uniform(0.1, 5.0, size=3000)
    atoms = np.array([30.0, 50.0])
    M = a.sum() + E.sum() + atoms.sum()
    lim = core.limit_NmUm(n, a.sum(), M)
    L = core.zador_L(core.zador_integral(a, M))
    vals = [core.construction_NmUm(n, a.sum(), M, Ls, E, len(atoms), j)[2] for j in range(2, 9)]
    excess = [v / lim - 1 for v in vals]
    # The road points are negligible only like h^(1/2), so convergence is slow;
    # the excess over the limit must shrink monotonically and stay above the Zador bound.
    assert all(x > y for x, y in zip(excess, excess[1:]))
    assert excess[-1] < 0.12
    assert min(vals) > L


def test_diffuse_masses_rejects_nonpositive():
    try:
        core.diffuse_masses([1.0, 2.0], [0.0, 2.0], [0.0, 0.0])
    except ValueError:
        return
    raise AssertionError("expected ValueError")
