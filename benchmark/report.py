"""Recompute the study totals from aggregate joint counts using the Python standard library."""

import csv
from collections import Counter
from pathlib import Path

MODES = ("front", "rear", "front_first", "rear_first")


def read(table):
    with Path(__file__).with_name(table + ".csv").open(newline="") as f:
        for r in csv.DictReader(f):
            n = int(r.pop("count"))
            if n < 1:
                raise ValueError("Expected positive frequencies")
            yield r, n


def compare():
    totals = {gap: Counter() for gap in ("0.5", "1.0", "1.5")}
    for row, n in read("outcomes"):
        c = totals[row.pop("gap_m")]
        if any(v not in ("0", "1") for v in row.values()):
            raise ValueError("Expected binary outcomes")
        for field, value in row.items():
            c[field] += n * int(value)
        for m in MODES:
            if row[m + "_global"] > row[m + "_regional"]:
                raise ValueError("A global agreement requires a regional agreement")
        a, b = int(row["rear_global"]), int(row["rear_first_global"])
        c[("neither", "gain", "loss", "both")[2 * a + b]] += n
        c["queries"] += n
    return totals


def coverage():
    totals = Counter()
    for r, n in read("coverage"):
        src = r["source"]
        totals[src] += n
        if r["passed"] == "":
            totals[src + "_gap"] += n
            continue
        if r["top5"] == "1":
            totals[src + "_hit"] += n
        if r["passed"] == "1":
            totals[src + "_pass"] += n
    return totals


def cuts():
    totals = {"route": Counter(), "trial": Counter()}
    for r, n in read("boundary"):
        c = totals[r["source"]]
        c["queries"] += n
        for mode in ("baseline", "visual_gap"):
            c[mode] += n * (r[mode] == "UNIQUE")
        c["crop_accepted"] += n * (r["crop_reason"] == "search_complete")
        c[r["crop_reason"]] += n
    return totals


if __name__ == "__main__":
    for gap, c in compare().items():
        print(gap, "m exclusion,", c["queries"], "queries")
        print("camera order     hit   regional   global")
        for mode in MODES:
            print(f"{mode:14}", *(f"{c[mode + '_' + s]:7d}" for s in ("hit", "regional", "global")))
        print("Gains", c["gain"], "losses", c["loss"], "net", c["gain"] - c["loss"])
    print("Coverage", dict(coverage()))
    for name, c in cuts().items():
        print(name, dict(c))
