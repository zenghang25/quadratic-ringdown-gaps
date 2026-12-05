"""Optional reconstruction of the network 442 input table using qnm 0.4.4.

The ordinary network calculation reads the bundled CSV. This separate step
repeats the prograde, spin-weight -2 Kerr calculation in remnant-mass units.
"""
import argparse
import csv
import json
from pathlib import Path


DATA = Path(__file__).resolve().parent / "data"
SPIN_STEP = 1e-4


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, default=DATA / "overtone442_frequencies.csv")
    args = parser.parse_args()
    import qnm

    manifest = json.loads((DATA / "sector_holdout_inputs.json").read_text(encoding="utf-8"))
    if qnm.__version__ != manifest["qnm"]:
        raise RuntimeError(f"The frequency reconstruction uses qnm {manifest['qnm']}")
    mode = qnm.modes_cache(s=-2, l=4, m=4, n=2)
    rows = []
    for source in manifest["records"]:
        if source["resolution"] != "high":
            continue
        spin = source["spin"]
        frequency = mode(a=spin)[0]
        slope = (mode(a=spin + SPIN_STEP)[0] - mode(a=spin - SPIN_STEP)[0]) / (2 * SPIN_STEP)
        if abs(frequency - complex(*source["omega_extra"]["442"])) > 1e-10:
            raise ArithmeticError(f"Sector and network 442 frequencies disagree for {source['case']}")
        rows.append(dict(case=source["case"], spin=spin, omega_real=frequency.real,
                         omega_imag=frequency.imag, domega_real=slope.real, domega_imag=slope.imag))
    if len({r["case"] for r in rows}) != len(rows) or len(rows) != 10:
        raise ValueError("Expected ten distinct high-resolution sources")
    with args.output.open("w", encoding="utf-8", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=rows[0], lineterminator="\n")
        writer.writeheader()
        writer.writerows(rows)
    print(f"Wrote {len(rows)} Kerr frequencies and central spin derivatives to {args.output}.")


if __name__ == "__main__":
    main()
