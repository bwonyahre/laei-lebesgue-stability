#!/usr/bin/env python3
"""Recompute every number of Section 7 from data/derived/.

    python src/run_pipeline.py
    python check_paper_numbers.py --results results/results.json
"""
import json
import math
from pathlib import Path

import numpy as np
import pandas as pd

import core

ROOT = Path(__file__).resolve().parents[1]
DATA = ROOT / "data" / "derived"
OUT = ROOT / "results"
TRANSPORT = ["Aviation", "Rail", "River"]
INDUSTRY = ["Heat and Power Generation", "Industrial Processes", "Waste"]


def load_grid():
    g = pd.read_csv(DATA / "grid_nox_2022.csv.gz")
    g["nox"] = g["nox"].fillna(0.0)
    g["i"] = ((g.easting - 500) // 1000).astype(int)   # south-west corner, km
    g["j"] = ((g.northing - 500) // 1000).astype(int)
    return g


def load_links():
    parts = sorted(DATA.glob("links_nox_2022_part*.csv.gz"))
    links = pd.concat([pd.read_csv(p) for p in parts], ignore_index=True)
    if links.TOID.duplicated().any():
        raise ValueError("link identifiers are not unique")
    xy = [np.array([p.split() for p in c.split(";")], float) / 1000 for c in links.coords]
    return xy, links.nox_t_yr.fillna(0.0).to_numpy()


def allocate(xy, mass):
    """Spread each link over the 1 km squares it crosses, in proportion to length."""
    cells, lengths = {}, np.zeros(len(xy))
    for n, (line, m) in enumerate(zip(xy, mass)):
        segments = list(zip(line, line[1:]))
        total = lengths[n] = sum(math.dist(p, q) for p, q in segments)
        for p, q in segments:
            cuts = {0.0, 1.0}
            for a, b in zip(p, q):
                if a != b:
                    for k in range(math.floor(min(a, b)) + 1, math.ceil(max(a, b))):
                        cuts.add((k - a) / (b - a))
            cuts = sorted(cuts)
            for t0, t1 in zip(cuts, cuts[1:]):
                mid = p + (t0 + t1) / 2 * (q - p)
                key = (math.floor(mid[0]), math.floor(mid[1]))
                cells[key] = cells.get(key, 0.0) + m * (t1 - t0) * math.dist(p, q) / total
    return cells, lengths


def main():
    g = load_grid()
    xy, W = load_links()
    cells, Ls = allocate(xy, W)

    def per_square(mask):
        return g[mask].groupby(["i", "j"]).nox.sum()

    sq = pd.DataFrame({"G": per_square(g.nox >= 0),
                       "A": per_square(g.Source == "Part A1"),
                       "R": per_square(g.Sector == "Road Transport")}).fillna(0.0)
    sq["E"] = [cells.get(k, 0.0) for k in sq.index]
    a = core.diffuse_masses(sq.G, sq.A, sq.E)

    outside = sum(v for k, v in cells.items() if k not in sq.index)
    r = {"n_squares": len(sq), "n_links": len(W), "n_atoms_partA1": int((sq.A > 0).sum()),
         "grid_total_t": sq.G.sum(), "links_total_t": W.sum(),
         "links_outside_grid_t": outside, "links_inside_grid_t": sq.E.sum(),
         "road_category_grid_t": sq.R.sum(), "minor_roads_cold_start_t": sq.R.sum() - sq.E.sum(),
         "partA1_total_t": sq.A.sum(), "partA1_largest_t": sq.A.max(),
         "min_diffuse_square_t": a.min(), "road_length_km": Ls.sum()}
    r.update(core.shares(a, sq.A, W.sum(), outside))
    M, mac, n = r["total_M_t"], r["diffuse_t"], len(sq)

    L = core.zador_L(core.zador_integral(a, M))
    r["bexley_share_pct"] = 100 * sq.A.max() / M
    r["zador_integral_km"] = core.zador_integral(a, M)
    r["zador_L_km2"] = L
    r["zador_L_uniform_km2"] = core.Q22 * n * mac / M
    r["ratio_L_over_uniform"] = L / r["zador_L_uniform_km2"]
    r["w2_floor_N1e4_m"] = 1000 * math.sqrt(L / 1e4)
    r["limit_NmUm_km2"] = core.limit_NmUm(n, mac, M)
    r["limit_NmUm_road_pieces_h_km2"] = r["limit_NmUm_km2"] + n * W.sum() / (12 * M)
    r["ratio_upper_over_lower"] = r["limit_NmUm_km2"] / L

    atoms = r["n_atoms_partA1"]
    singular_mass = W.sum() + sq.A.sum()
    rows = []
    for j in range(6):
        h = 0.5 ** j
        N, U, NU = core.construction_NmUm(n, mac, M, Ls, W, atoms, j)
        pieces = np.maximum(1, np.ceil(Ls / h ** 1.5))
        Ns = int(pieces.sum()) + atoms
        Us = float(np.sum(W / singular_mass * (Ls / pieces) ** 2 / 12))
        rows.append({"h_m": 1000 * h, "N": N, "NmUm": NU, "N_singular": Ns, "NmUm_singular": Ns * Us})
    r["NmUm_coarsest_km2"], r["NmUm_finest_km2"] = rows[0]["NmUm"], rows[-1]["NmUm"]
    r["singular_NmUm_coarsest_km2"] = rows[0]["NmUm_singular"]
    r["singular_NmUm_finest_km2"] = rows[-1]["NmUm_singular"]
    r["Nm_max"] = rows[-1]["N"]

    # Sensitivity: take categories out of the diffuse part; M is unchanged.
    for step, sectors in enumerate([[], TRANSPORT, TRANSPORT + INDUSTRY], 1):
        removed = per_square(g.Sector.isin(sectors) & (g.Source != "Part A1")
                             & (g["Main Source Category"] != "Domestic"))
        rest = a - (sq.R - sq.E).to_numpy() - removed.reindex(sq.index, fill_value=0.0).to_numpy()
        if rest.min() < -1e-6:
            raise ValueError("negative diffuse mass in sensitivity step")
        rest = np.clip(rest, 0.0, None)
        r[f"sens{step}_share_pct"] = 100 * rest.sum() / M
        r[f"sens{step}_L_km2"] = core.zador_L(core.zador_integral(rest, M))

    i = sq.index.get_level_values(0).to_numpy()
    j_ = sq.index.get_level_values(1).to_numpy()
    grid2d = np.zeros((j_.max() - j_.min() + 1, i.max() - i.min() + 1))
    grid2d[j_ - j_.min(), i - i.min()] = a
    for k in (1, 2, 4, 8):
        r[f"agg_L_k{k}_km2"] = core.aggregated_zador_L(grid2d, M, k)

    OUT.mkdir(exist_ok=True)
    (OUT / "results.json").write_text(json.dumps({k: float(v) for k, v in r.items()},
                                                 indent=2, sort_keys=True), encoding="utf-8")
    pd.DataFrame(rows).to_csv(OUT / "construction.csv", index=False)
    print("wrote results/results.json and results/construction.csv")


if __name__ == "__main__":
    main()
