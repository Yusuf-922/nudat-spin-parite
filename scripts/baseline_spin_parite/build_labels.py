"""Build definite ENSDF labels and a reproducible shared nuclide split."""
import csv
import hashlib
from pathlib import Path
import re

ROOT = Path(__file__).resolve().parent
SOURCE = Path.home() / "Downloads/nudat/master/nudat_master_simplified_91.csv"
J = r"\d+(?:/2)?"
P = r"[+-]"

def labels(raw):
    if match := re.fullmatch(f"({J})({P})", raw):
        return match.groups()
    if match := re.fullmatch(rf"({J})\(({P})\)", raw):
        return match[1], ""
    if match := re.fullmatch(rf"\((?:{J})(?:,{J})*\)({P})", raw):
        return "", match[1]
    if re.fullmatch(J, raw):
        return raw, ""
    if re.fullmatch(P, raw):
        return "", raw
    candidate = rf"(?:{J}|\({J}\)){P}"
    if re.fullmatch(rf"{candidate}(?:,{candidate})+", raw):
        signs = {candidate[-1] for candidate in raw.split(",")}
        return "", next(iter(signs)) if len(signs) == 1 else ""
    return "", ""

def build():
    with SOURCE.open(encoding="utf-8-sig", newline="") as stream:
        rows = list(csv.DictReader(stream))
    keys = {(int(row["z"]), int(row["n"])) for row in rows}
    ordered = sorted(keys, key=lambda key: hashlib.sha256(
        f"NuDat-20261113/{key[0]}/{key[1]}".encode()).digest())
    train = set(ordered[:round(.2 * len(ordered))])
    fields = ["row_id", "name", "z", "n", "level_order", "level_energy_keV",
              "spinParity", "spin", "parity", "split"]
    with (ROOT / "labels.csv").open("w", encoding="utf-8", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=fields)
        writer.writeheader()
        for index, row in enumerate(rows, 1):
            spin, parity = labels(row["spinParity"].strip())
            writer.writerow(dict(
                {field: row[field] for field in fields[1:7]},
                row_id=index, spin=spin, parity=parity,
                split="train" if (int(row["z"]), int(row["n"])) in train else "test",
            ))

if __name__ == "__main__":
    build()

