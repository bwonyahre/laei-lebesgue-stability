#!/usr/bin/env python3
"""Draw fig_combined.png (run src/run_pipeline.py first)."""
import json

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from matplotlib.collections import LineCollection
from matplotlib.colors import LogNorm

from run_pipeline import OUT, allocate, load_grid, load_links


def main():
    g = load_grid()
    xy, W = load_links()
    cells, _ = allocate(xy, W)
    res = json.loads((OUT / "results.json").read_text())
    seq = pd.read_csv(OUT / "construction.csv")

    total = g.groupby(["i", "j"]).nox.sum()
    a1 = g[g.Source == "Part A1"].groupby(["i", "j"]).nox.sum().reindex(total.index, fill_value=0)
    diffuse = total - a1 - np.array([cells.get(k, 0.0) for k in total.index])
    i = total.index.get_level_values(0).to_numpy()
    j = total.index.get_level_values(1).to_numpy()
    z = np.full((j.max() - j.min() + 1, i.max() - i.min() + 1), np.nan)
    z[j - j.min(), i - i.min()] = diffuse.to_numpy()

    plt.rcParams.update({"font.size": 8, "font.family": "serif", "mathtext.fontset": "cm"})
    fig, (ax, bx) = plt.subplots(1, 2, figsize=(7.2, 3.2), gridspec_kw={"width_ratios": [1.3, 1]})
    im = ax.imshow(z, origin="lower", cmap="Greys", interpolation="nearest",
                   norm=LogNorm(vmin=1, vmax=np.nanmax(z)),
                   extent=[i.min(), i.max() + 1, j.min(), j.max() + 1])
    ax.add_collection(LineCollection(xy, colors="#2a6fb0", linewidths=0.2, alpha=0.4, rasterized=True))
    pos = a1[a1 > 0]
    ax.scatter(pos.index.get_level_values(0) + 0.5, pos.index.get_level_values(1) + 0.5,
               s=5 + 0.35 * pos.to_numpy() ** 0.75, c="#c0392b", edgecolor="white",
               linewidth=0.3, zorder=3)
    ax.set_aspect("equal")
    ax.set_xlabel("Easting (km)")
    ax.set_ylabel("Northing (km)")
    fig.colorbar(im, ax=ax, shrink=0.75, label=r"area-source NO$_x$ (t yr$^{-1}$ per km$^2$)")
    ax.set_title("(a)")

    bx.loglog(seq.h_m, seq.NmUm, "o-", c="k", label="full measure")
    bx.loglog(seq.h_m, seq.NmUm_singular, "s--", c="#2a6fb0", label="singular part")
    bx.axhline(res["zador_L_km2"], c="#c0392b", ls=":", label=f"Zador bound $L={res['zador_L_km2']:.1f}$")
    bx.axhline(res["limit_NmUm_km2"], c="gray", ls="-.", lw=0.8,
               label=f"limit of $N_mU_m$ $={res['limit_NmUm_km2']:.1f}$")
    bx.invert_xaxis()
    bx.set_xlabel("mesh size $h_m$ (m)")
    bx.set_ylabel(r"$N_mU_m$ (km$^2$)")
    bx.legend(fontsize=6.5, frameon=False, loc="lower left")
    bx.set_title("(b)")
    fig.tight_layout()
    fig.savefig(OUT / "fig_combined.png", dpi=400)


if __name__ == "__main__":
    main()
