"""Core computations of Section 7 (no file or GIS dependencies).

Everything here works on plain arrays, so it can be tested on synthetic
data. The reading of the LAEI files is in laei_io.py.

Notation follows the paper: squares s with diffuse mass a_s (t/yr), total
mass M, Part A1 atoms, major-road links with mass E_l and length len_l (km).
"""
import math
import numpy as np

Q22 = 5.0 / (18.0 * math.sqrt(3.0))   # Zador constant, d = p = 2 (hexagonal lattice)


def diffuse_masses(grid_total, partA1, links_alloc):
    """a_s = G_s - A_s - E_s, square by square. Raises if any a_s <= 0."""
    a = np.asarray(grid_total, float) - np.asarray(partA1, float) - np.asarray(links_alloc, float)
    if not np.all(a > 0):
        bad = int(np.sum(a <= 0))
        raise ValueError(f"{bad} squares have a_s <= 0 after removing Part A1 and links")
    return a


def shares(a, partA1, links_total, links_outside):
    """Masses and shares of the three components (percent of M)."""
    m_ac = float(np.sum(a))
    m_sd = float(np.sum(partA1))
    m_sc = float(links_total)
    M = m_ac + m_sd + m_sc          # links outside the grid are in m_sc, not in the grid
    return {
        "total_M_t": M,
        "diffuse_t": m_ac,
        "share_ac_pct": 100 * m_ac / M,
        "share_sd_pct": 100 * m_sd / M,
        "share_sc_pct": 100 * m_sc / M,
    }


def zador_integral(a, M, cell_area=1.0):
    """int sqrt(f) dx for f = a_s / (M |Q_s|) on each square (result in km if cell_area in km^2)."""
    a = np.asarray(a, float)
    return float(np.sum(np.sqrt(a / M) * math.sqrt(cell_area)))


def zador_L(integral):
    return Q22 * integral ** 2


def aggregated_zador_L(a_grid, M, k):
    """L after averaging the density over k x k blocks of squares.

    a_grid : 2-D array of a_s on the regular 1 km grid, 0 where no square.
    Empty cells inside a block count as zero mass (the block density is the
    block mass over k^2 km^2). Edge blocks are padded with zeros.
    """
    a_grid = np.asarray(a_grid, float)
    ny, nx = a_grid.shape
    py, px = (-ny) % k, (-nx) % k
    g = np.pad(a_grid, ((0, py), (0, px)))
    blocks = g.reshape(g.shape[0] // k, k, g.shape[1] // k, k).sum(axis=(1, 3))
    # density f_b = A_b / (M k^2); integral over the block = k^2 * sqrt(f_b) = k * sqrt(A_b/M)
    integral = float(np.sum(k * np.sqrt(blocks / M)))
    return zador_L(integral)


def construction_NmUm(n_sq, m_ac, M, link_len_km, link_mass_t, atoms, j):
    """N_m U_m for the grid-based construction at mesh h = 1/2**j km.

    Diffuse mass of each square is cut into 4**j sub-squares of side h and put
    at their centres: U_diffuse = (m_ac/M) h^2/6. Each link is cut into
    ceil(len / l) pieces with l = h**1.5 (km); the mass of a piece sits at
    its midpoint: contribution (E_l/M) * piece_len^2 / 12. The `atoms` Part A1
    points are kept. Returns (N_m, U_m, N_m * U_m).
    """
    h = 1.0 / 2 ** j
    l = h ** 1.5
    L = np.asarray(link_len_km, float)
    E = np.asarray(link_mass_t, float)
    n_pieces = np.maximum(1, np.ceil(L / l)).astype(np.int64)
    piece_len = L / n_pieces
    U = (m_ac / M) * h * h / 6.0 + float(np.sum((E / M) * piece_len ** 2 / 12.0))
    N = n_sq * 4 ** j + int(n_pieces.sum()) + int(atoms)
    return N, U, N * U


def limit_NmUm(n_sq, m_ac, M):
    return n_sq * m_ac / (6.0 * M)
