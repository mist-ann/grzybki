#!/usr/bin/env python3
"""Generate the LaTeX table bodies of the report from results/ (Polish number format).

Run from the repository root:  python3 docs/raport/make_tables.py
Writes docs/raport/tables/*.tex, which Raport_Grzybki_pelny.tex reads.
"""

from __future__ import annotations

import csv
import re
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
RESULTS = ROOT / "results"
OUT = Path(__file__).resolve().parent / "tables"

INSTANCE = {"poland_stations_15": r"\texttt{stations\_15}", "poland_stations_30": r"\texttt{stations\_30}"}
ALGORITHM = {"FGO": "FGO", "Differential evolution": "Ewolucja różnicowa", "Random search": "Losowe przeszukiwanie"}
CITY = {"Warsaw": "Warszawa", "Bielsko-Biala": "Bielsko-Biała"}


def rows(path: Path) -> list[dict[str, str]]:
    with path.open(encoding="utf-8") as handle:
        return list(csv.DictReader(handle))


def num(text: str) -> str:
    """'0.9078' -> '0{,}9078'; '1,702,139' -> '1\\,702\\,139'."""
    text = text.strip()
    if re.fullmatch(r"\d{1,3}(,\d{3})+", text):
        return text.replace(",", r"\,")
    return re.sub(r"(\d)\.(\d)", r"\1{,}\2", text)


def interval(text: str) -> str:
    """'0.9078 [0.9062, 0.9108]' -> '0{,}9078 [0{,}9062; 0{,}9108]'; percents too."""
    text = text.replace("%", "")
    text = re.sub(r"\[([^,\]]+),\s*([^\]]+)\]", r"[\1; \2]", text)
    return num(text)


def formulation(name: str) -> str:
    if name == "euclidean":
        return "euklidesowe"
    match = re.fullmatch(r"corridor_a([\d.]+)", name)
    return rf"korytarzowe, $\alpha = {num(match.group(1))}$" if match else name


def write(name: str, lines: list[str]) -> None:
    OUT.mkdir(parents=True, exist_ok=True)
    (OUT / f"{name}.tex").write_text("\n".join(lines) + "\n", encoding="utf-8")


def main() -> None:
    algorithms = rows(RESULTS / "tables" / "algorithms.csv")
    lines, previous = [], None
    for r in algorithms:
        key = (r["instance"], r["formulation"])
        if previous is not None and key != previous:
            lines.append(r"\midrule")
        label = f"{INSTANCE[r['instance']]}, {formulation(r['formulation'])}" if key != previous else ""
        best = r"\textbf{" + interval(r["J median [IQR]"]) + "}" if r["algorithm"] == "FGO" else interval(r["J median [IQR]"])
        lines.append(f"{label} & {ALGORITHM[r['algorithm']]} & {best} & {num(r['best'])} & {num(r['worst'])} & {r['evals/s']} \\\\")
        previous = key
    write("algorithms", lines)

    lines = []
    for r in rows(RESULTS / "tables" / "wilcoxon.csv"):
        other = ALGORITHM[r["comparison"].replace("FGO vs ", "")]
        p = float(r["Wilcoxon p (two-sided)"])
        p_text = num(f"{p:.3f}") + ("" if p < 0.05 else r"\textsuperscript{n.i.}")
        lines.append(
            f"{INSTANCE[r['instance']]} & {formulation(r['formulation'])} & {other} & {r['FGO better']} & "
            f"${num(r['median J difference (FGO - other)'])}$ & {p_text} \\\\"
        )
    write("wilcoxon", lines)

    lines, previous = [], None
    for r in rows(RESULTS / "tables" / "alpha_sweep.csv"):
        if previous is not None and r["instance"] != previous:
            lines.append(r"\midrule")
        alpha = r["alpha"].replace(" (= euclidean)", "")
        alpha_text = num(alpha) + (r"\textsuperscript{*}" if "euclidean" in r["alpha"] else "")
        lines.append(
            f"{INSTANCE[r['instance']] if r['instance'] != previous else ''} & {alpha_text} & {interval(r['J (own objective)'])} & "
            f"{interval(r['J geometric'])} & {r['length km']} & {interval(r['within 2 km of rail'])} & "
            f"{interval(r['within 5 km of rail'])} & {interval(r['within 5 km of reference'])} \\\\"
        )
        previous = r["instance"]
    write("alpha", lines)

    lines = []
    for r in rows(RESULTS / "data" / "real_network.csv"):
        source = "najkrótsze ścieżki" if r["reference built from"] == "shortest paths" else "najszybsze ścieżki"
        length = num(f"{int(r['C km']):,}")
        track = num(f"{int(r['track km']):,}")
        lines.append(
            f"{INSTANCE[r['instance']]} & {source} & {num(r['J'])} & {length} & {track} & "
            f"{num(r['D'])} & {num(r['D_time'])} & {num(r['FT'])} \\\\"
        )
    write("real", lines)

    lines = []
    for r in rows(RESULTS / "tables" / "real_vs_fgo.csv"):
        length = num(f"{int(r['C km FGO']):,}")
        lines.append(
            f"{INSTANCE[r['instance']]} & {formulation(r['FGO formulation'])} & {interval(r['J geometric FGO'])} & "
            f"{num(r['J real network'])} & {length} & "
            f"{num(r['D FGO'])} & {num(r['FT FGO'])} & {num(r['Spearman pair length'])} \\\\"
        )
    write("realfgo", lines)

    lines = []
    for r in rows(RESULTS / "data" / "stations_30.csv")[:15]:
        how = "węzeł" if r["snapped by"] == "node" else "podział krawędzi"
        lines.append(
            f"{r['rank']} & {CITY.get(r['city'], r['city'])} & {r['station']} & {num(r['population (GeoNames)'])} & {r['snap to rail graph m']} & {how} \\\\"
        )
    write("stations", lines)

    lines = []
    for r in rows(RESULTS / "data" / "demand_top_pairs.csv")[:8]:
        pair = r["pair"]
        for english, polish in CITY.items():
            pair = pair.replace(english, polish)
        share = num(r["share of demand"]).replace("%", r"\,\%")
        lines.append(f"{pair} & {share} \\\\")
    write("demand", lines)
    print(f"wrote {len(list(OUT.glob('*.tex')))} tables to {OUT}")


if __name__ == "__main__":
    main()
