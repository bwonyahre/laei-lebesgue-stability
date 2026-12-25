#!/usr/bin/env python3
"""Extract the data used in Section 7 from the two official LAEI 2022 archives.

    python src/extract.py LAEI2022-Emissions-Summary-Excel.zip \
        LAEI2022-Emissions-Detailed-Road-Transport-Major-Roads-GIS.zip

Writes to data/derived/. Standard library only.
"""
import csv
import gzip
import hashlib
import io
import re
import shutil
import sqlite3
import struct
import sys
import tempfile
import zipfile
from pathlib import Path
from xml.etree import ElementTree as ET

NS = "{http://schemas.openxmlformats.org/spreadsheetml/2006/main}"
RNS = "{http://schemas.openxmlformats.org/officeDocument/2006/relationships}"
SHEET = "Emissions by Grid ID"
LAYER = "nox-major-roads-link-emissions"
KEEP = ["Year", "Grid ID 2019", "LAEI 1km2 ID", "easting", "northing", "Zone",
        "Borough", "Main Source Category", "Sector", "Source", "nox", "Emissions Unit"]
OUT = Path(__file__).resolve().parents[1] / "data" / "derived"
PART = 200_000_000  # maximum uncompressed size of one link file


def sha256(path):
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def member(path, suffix, tmp):
    """Return the requested file, unpacking it from the archive if needed."""
    path = Path(path)
    if path.suffix.lower() == suffix:
        return path
    with zipfile.ZipFile(path) as z:
        names = [n for n in z.namelist()
                 if n.lower().endswith(suffix) and not n.startswith("__MACOSX")]
        if suffix == ".gpkg":
            names = [n for n in names if "nox" in n.lower()] or names
        if len(names) != 1:
            sys.exit(f"{path.name}: {suffix} files found: {names}")
        target = Path(tmp) / Path(names[0]).name
        with z.open(names[0]) as src, open(target, "wb") as dst:
            shutil.copyfileobj(src, dst, 1 << 20)
    return target


def column(ref):
    n = 0
    for ch in re.match(r"[A-Z]+", ref).group(0):
        n = n * 26 + ord(ch) - 64
    return n - 1


def extract_grid(xlsx):
    with zipfile.ZipFile(xlsx) as z:
        rels = ET.fromstring(z.read("xl/_rels/workbook.xml.rels"))
        targets = {r.get("Id"): r.get("Target") for r in rels}
        book = ET.fromstring(z.read("xl/workbook.xml"))
        rid = next((s.get(RNS + "id") for s in book.iter(NS + "sheet")
                    if s.get("name") == SHEET), None)
        if rid is None:
            sys.exit(f"Sheet {SHEET!r} not found.")
        target = targets[rid].lstrip("/")
        target = target if target.startswith("xl/") else "xl/" + target

        shared = []
        if "xl/sharedStrings.xml" in z.namelist():
            with z.open("xl/sharedStrings.xml") as f:
                for _, el in ET.iterparse(f):
                    if el.tag == NS + "si":
                        shared.append("".join(t.text or "" for t in el.iter(NS + "t")))
                        el.clear()

        kept = 0
        index = None
        with z.open(target) as f, gzip.open(OUT / "grid_nox_2022.csv.gz", "wt",
                                            newline="", encoding="utf-8") as out:
            writer = csv.writer(out)
            writer.writerow(KEEP)
            root = None
            for event, el in ET.iterparse(f, events=("start", "end")):
                if event == "start":
                    if el.tag == NS + "sheetData":
                        root = el
                    continue
                if el.tag != NS + "row":
                    continue
                values = {}
                for c in el.findall(NS + "c"):
                    v = c.find(NS + "v")
                    if v is None:
                        text = "".join(t.text or "" for t in c.iter(NS + "t"))
                    else:
                        text = shared[int(v.text)] if c.get("t") == "s" else v.text
                    values[column(c.get("r"))] = text
                root.clear()
                if index is None:
                    header = [values.get(i, "") for i in range(max(values) + 1)]
                    missing = [k for k in KEEP if k not in header]
                    if missing:
                        sys.exit(f"Missing columns: {missing}\nColumns read: {header}")
                    index = [header.index(k) for k in KEEP]
                    continue
                if values.get(index[0], "").split(".")[0] == "2022":
                    writer.writerow([values.get(i, "") for i in index])
                    kept += 1
    print(f"Grid: {kept} rows for 2022")


def line_coordinates(blob):
    """Read a GeoPackage LINESTRING."""
    envelope = (blob[3] >> 1) & 7
    off = 8 + {0: 0, 1: 32, 2: 48, 3: 48, 4: 64}[envelope]
    order = "<" if blob[off] == 1 else ">"
    kind = struct.unpack_from(order + "I", blob, off + 1)[0]
    if kind != 2:
        sys.exit(f"Unexpected geometry type {kind}")
    n = struct.unpack_from(order + "I", blob, off + 5)[0]
    xy = struct.unpack_from(order + "%dd" % (2 * n), blob, off + 9)
    return ";".join(f"{xy[2 * i]:.2f} {xy[2 * i + 1]:.2f}" for i in range(n))


def extract_links(gpkg):
    con = sqlite3.connect(gpkg)
    columns = {r[1].lower(): r[1] for r in con.execute(f'pragma table_info("{LAYER}")')}
    geom = con.execute("select column_name from gpkg_geometry_columns where table_name=?",
                       (LAYER,)).fetchone()
    if geom is None or "toid" not in columns or "road-total-2022" not in columns:
        sys.exit(f"Unexpected layer or columns: {list(columns.values())}")
    query = (f'select "{columns["toid"]}", "{columns["road-total-2022"]}", "{geom[0]}" '
             f'from "{LAYER}"')
    header = "TOID,nox_t_yr,coords\n"
    part, size, count, out = 0, PART, 0, None
    for toid, nox, blob in con.execute(query):
        if size >= PART:
            if out:
                out.close()
            part, size = part + 1, 0
            out = gzip.open(OUT / f"links_nox_2022_part{part}.csv.gz", "wt", encoding="utf-8")
            out.write(header)
        buf = io.StringIO()
        csv.writer(buf, lineterminator="\n").writerow(
            [toid, "" if nox is None else repr(nox), line_coordinates(blob)])
        line = buf.getvalue()
        out.write(line)
        size += len(line)
        count += 1
    if out:
        out.close()
    con.close()
    print(f"Roads: {count} links")


def main():
    if len(sys.argv) != 3:
        sys.exit(__doc__)
    OUT.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory() as tmp:
        extract_grid(member(sys.argv[1], ".xlsx", tmp))
        extract_links(member(sys.argv[2], ".gpkg", tmp))
    with open(OUT / "source_checksums.txt", "w", encoding="utf-8") as f:
        for p in sys.argv[1:]:
            f.write(f"{sha256(p)}  {Path(p).name}\n")
    print("\nFiles written:")
    for p in sorted(OUT.iterdir()):
        print(f"  {p}  ({p.stat().st_size / 1e6:.1f} Mo)")


if __name__ == "__main__":
    main()
