#!/usr/bin/env python3
"""Check the numbers reported in Section 7 of the manuscript.

Two independent checks:

1. Internal consistency (always run). Quantities that follow from the
   published totals by simple arithmetic or from closed formulas
   (shares, masses, the Zador constant, the limit of N_m U_m, ...) are
   recomputed and compared with the values printed in the paper.

2. Comparison with a pipeline output (optional). If --results points to a
   JSON file with the same keys as expected_results.json (flat mapping
   key -> number), every key present is compared with the reported value
   within the tolerance given in expected_results.json.

Usage
-----
    python check_paper_numbers.py
    python check_paper_numbers.py --results results/results.json

Exit status is 0 when every check passes and 1 otherwise.
"""
import argparse
import json
import math
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent


def load_expected(path):
    with open(path, encoding="utf-8") as fh:
        data = json.load(fh)
    return data["values"]


def derived(exp):
    """Recompute from basic inputs the quantities that follow from them."""
    v = {k: x["value"] for k, x in exp.items()}
    out = {}

    q22 = 5.0 / (18.0 * math.sqrt(3.0))

    out["links_inside_grid_t"] = v["links_total_t"] - v["links_outside_grid_t"]
    out["total_M_t"] = v["grid_total_t"] + v["links_outside_grid_t"]
    out["diffuse_t"] = (v["grid_total_t"] - v["partA1_total_t"]
                        - out["links_inside_grid_t"])
    out["minor_roads_cold_start_t"] = (v["road_category_grid_t"]
                                       - out["links_inside_grid_t"])

    m = out["total_M_t"]
    out["share_ac_pct"] = 100.0 * out["diffuse_t"] / m
    out["share_sd_pct"] = 100.0 * v["partA1_total_t"] / m
    out["share_sc_pct"] = 100.0 * v["links_total_t"] / m
    out["bexley_share_pct"] = 100.0 * v["partA1_largest_t"] / m

    n = v["n_squares"]
    m_ac = out["diffuse_t"]
    m_sc = v["links_total_t"]

    # Zador constant times (integral of sqrt(f))^2 for d = p = 2.
    out["zador_L_km2"] = q22 * v["zador_integral_km"] ** 2
    # Uniform density carrying the same diffuse mass over n squares of 1 km^2.
    out["zador_L_uniform_km2"] = q22 * n * m_ac / m
    out["ratio_L_over_uniform"] = v["zador_L_km2"] / v["zador_L_uniform_km2"]
    out["w2_floor_N1e4_m"] = 1000.0 * math.sqrt(v["zador_L_km2"] / 1e4)

    # Limit of N_m U_m for the grid-based construction (road pieces h^{3/2}).
    out["limit_NmUm_km2"] = n * m_ac / (6.0 * m)
    # Same with road pieces of length h: add the road contribution.
    out["limit_NmUm_road_pieces_h_km2"] = (out["limit_NmUm_km2"]
                                           + n * m_sc / (12.0 * m))
    out["ratio_upper_over_lower"] = (out["limit_NmUm_km2"]
                                     / v["zador_L_km2"])

    # Sensitivity: first step removes the minor-road and cold-start traffic.
    out["sens1_share_pct"] = (100.0
                              * (out["diffuse_t"] - out["minor_roads_cold_start_t"])
                              / m)
    return out


def compare(name, computed, exp, rows):
    reported = exp[name]["value"]
    tol = exp[name]["tol"]
    ok = abs(computed - reported) <= tol + 1e-12
    rows.append((name, computed, reported, tol, ok))
    return ok


def main():
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--expected", default=str(HERE / "expected_results.json"))
    ap.add_argument("--results", default=None,
                    help="JSON file with recomputed values (flat key -> number)")
    args = ap.parse_args()

    exp = load_expected(args.expected)
    rows = []
    all_ok = True

    for name, value in derived(exp).items():
        all_ok &= compare(name, value, exp, rows)

    if args.results:
        with open(args.results, encoding="utf-8") as fh:
            res = json.load(fh)
        missing = [k for k in exp if k not in res]
        for name, value in res.items():
            if name in exp:
                all_ok &= compare(name, float(value), exp, rows)
        if missing:
            print("Keys of expected_results.json absent from the results file "
                  "(not compared): " + ", ".join(missing))
            print()

    width = max(len(r[0]) for r in rows)
    print(f"{'quantity':<{width}}  {'recomputed':>14}  {'reported':>12}  "
          f"{'tol':>8}  status")
    for name, comp, rep, tol, ok in rows:
        print(f"{name:<{width}}  {comp:>14.4f}  {rep:>12.4f}  {tol:>8.3f}  "
              f"{'ok' if ok else 'MISMATCH'}")
    print()
    print("All checks passed." if all_ok else "Some checks failed.")
    return 0 if all_ok else 1


if __name__ == "__main__":
    sys.exit(main())
