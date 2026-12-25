# laei-lebesgue-stability

Code and data for the application (Section 7) of

> B. Bwo'nyahre Baïdi, Y. Kouakep Tchaptchie, D. E. Houpa Danga,
> *Stability of the Refined Lebesgue Decomposition under Weak and Wasserstein
> Convergence: An Application to Spatial Pollution-Source Modelling*.

## Reproduce the results

    pip install -r requirements.txt
    pytest -q tests
    python src/run_pipeline.py
    python check_paper_numbers.py --results results/results.json
    python src/make_figure.py          # results/fig_combined.png

`expected_results.json` lists the values printed in the paper with their tolerances.

## Data

`data/derived/` holds the two tables used in the paper, extracted from the
London Atmospheric Emissions Inventory (LAEI) 2022, May 2026 revision:

| File | Content |
|---|---|
| `grid_nox_2022.csv.gz` | 2022 NOx by source category and 1 km square (t/yr) |
| `links_nox_2022_part1.csv.gz` | major-road links: identifier, 2022 NOx (t/yr), vertices in EPSG:27700, rounded to 1 cm |
| `source_checksums.txt` | SHA-256 of the two official archives |

To rebuild them from the official archives:

    python src/extract.py LAEI2022-Emissions-Summary-Excel.zip \
        LAEI2022-Emissions-Detailed-Road-Transport-Major-Roads-GIS.zip

Source: Greater London Authority and Transport for London, *London Atmospheric
Emissions Inventory 2022*, [London Datastore](https://data.london.gov.uk/dataset/london-atmospheric-emissions-inventory-laei-2022-2lg5g).
The data are made available under the
[Open Government Licence v3.0](https://www.nationalarchives.gov.uk/doc/open-government-licence/version/3/).

## Licence

Code: MIT (see `LICENSE`). Data: Open Government Licence v3.0.
