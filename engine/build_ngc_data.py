"""Builds engine/data/ngc_ic.csv from the OpenNGC database (CC-BY-SA-4.0, by Mattia Verga and contributors).

    python engine/build_ngc_data.py path/to/OpenNGC/database_files/NGC.csv

Keeps galaxies, clusters and nebulae; drops stars, duplicates and objects that do not exist.
Output columns, separated by ';': name, type, ra, dec (degrees), size (arc minutes), messier, names.
"""
import csv
import os
import re
import sys

KIND = {"G": "galaxy", "GPair": "galaxy", "GTrpl": "galaxy", "GGroup": "galaxy",
        "OCl": "open", "GCl": "globular", "Cl+N": "cluster",
        "PN": "planetary", "HII": "nebula", "Neb": "nebula", "RfN": "nebula", "EmN": "nebula", "SNR": "nebula"}


def hours(s):
    h, m, sec = map(float, s.split(":"))
    return 15 * (h + m / 60 + sec / 3600)


def degrees(s):
    sign = -1 if s.strip().startswith("-") else 1
    d, m, sec = map(float, s.strip().lstrip("+-").split(":"))
    return sign * (d + m / 60 + sec / 3600)


def main(src):
    out = os.path.join(os.path.dirname(os.path.abspath(__file__)), "data", "ngc_ic.csv")
    n = 0
    with open(src, encoding="utf-8") as f, open(out, "w", encoding="utf-8", newline="") as o:
        w = csv.writer(o, delimiter=";")
        w.writerow(["name", "type", "ra", "dec", "size", "messier", "names"])
        for r in csv.DictReader(f, delimiter=";"):
            kind = KIND.get(r["Type"])
            if not kind or not r["RA"]:
                continue
            m = re.match(r"(NGC|IC)0*(\d+)", r["Name"])
            if not m:
                continue
            name = f"{m.group(1)}{int(m.group(2))}"
            size = r["MajAx"] or "10"
            names = ",".join(x.strip() for x in r["Common names"].split(",") if x.strip())
            w.writerow([name, kind, f"{hours(r['RA']):.5f}", f"{degrees(r['Dec']):.5f}", size, r["M"], names])
            n += 1
    print("wrote", n, "objects to", out)


if __name__ == "__main__":
    main(sys.argv[1])
