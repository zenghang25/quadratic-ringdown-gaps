"""Export the spin-weighted spheroidal--spherical mixing coefficients at the stencil points.

Reads source spins, frequencies, and spin derivatives from repro/ in the repository
root (or an archive) and evaluates the nested mixing() helper without modifying inputs.
"""
import argparse
import ast
import csv
from functools import lru_cache
import hashlib
from io import BytesIO
import os
from pathlib import Path
from tempfile import TemporaryDirectory
from zipfile import ZipFile

for variable in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "BLIS_NUM_THREADS"):
    os.environ[variable] = "1"

import numpy as np

SCRIPT_HASHES = {
    "0c5ceb66c01285e18fce4d4a2305335487e87ea309af8a852cae7013a469f196",
    "6610466cd79c0733726a978fe03027ca4018546bd082870de1008ccab6c37ebd",
}
CASES = ("0001", "0002", "0003", "0004", "0005", "0006", "0007", "0010", "0011", "0012")


def get_assignment(tree, name):
    return next(ast.literal_eval(n.value) for n in tree.body if isinstance(n, ast.Assign)
                and any(isinstance(k, ast.Name) and k.id == name for k in n.targets))


def get_mixing(script):
    import qnm
    from qnm.angular import C_and_sep_const_closest

    if qnm.__version__ != "0.4.4":
        raise ValueError("Expected qnm 0.4.4.")
    source = script.read_bytes()
    if hashlib.sha256(source).hexdigest() not in SCRIPT_HASHES:
        raise ValueError("Expected angular_check.py or diagnostic.py from this directory.")
    tree = ast.parse(source)
    calculate = next(n for n in tree.body if isinstance(n, ast.FunctionDef) and n.name == "calculate")
    function = next(n for n in calculate.body if isinstance(n, ast.FunctionDef) and n.name == "mixing")
    helpers = {"SPIN_WEIGHT": get_assignment(tree, "SPIN_WEIGHT"), "lru_cache": lru_cache,
               "np": np, "C_and_sep_const_closest": C_and_sep_const_closest}
    exec(compile(ast.Module(body=[function], type_ignores=[]), str(script), "exec"), helpers)
    return helpers["mixing"], get_assignment(tree, "STEP")


def read_baseline_bytes(baseline: Path, rel: str) -> bytes:
    if baseline.is_dir():
        return (baseline / rel).read_bytes()
    with ZipFile(baseline) as archive:
        return archive.read(rel)


def export(baseline, script, output):
    mixing, step = get_mixing(script)
    rows = []
    modes = get_assignment(ast.parse(read_baseline_bytes(baseline, "repro/tdi.py")), "KERR")
    for case in CASES:
        raw = read_baseline_bytes(baseline, f"repro/data/extcce/ext_{case}_high.npz")
        with np.load(BytesIO(raw), allow_pickle=False) as data:
            spin = float(data["spin"])
            omega, domega = data["omega"], data["domega"]
        om = omega[:4]
        plus = om + step * domega[:4]
        minus = om - step * domega[:4]
        states = [
            ("reference", spin, omega, omega, spin * omega),
            ("lnM_plus", spin, om, om * (1 - step), spin * om),
            ("lnM_minus", spin, om, om * (1 + step), spin * om),
            ("chi_plus", spin + step, plus, plus, (spin + step) * plus),
            ("chi_minus", spin - step, minus, minus, (spin - step) * minus),
        ]
        for state, chi, angular_omega, response_omega, c in states:
            for k, ck in enumerate(c):
                ell, m, n = modes[k]
                weights = mixing(ell, m, ck)
                for lp, coeff in enumerate(weights, start=max(2, abs(m))):
                    rows.append(dict(case=case, mode_index=k, ell=ell, m=m, n=n,
                                     ell_spherical=lp, stencil=state, spin_base=spin, spin_at_point=chi,
                                     omega_angular_re=angular_omega[k].real, omega_angular_im=angular_omega[k].imag,
                                     omega_response_re=response_omega[k].real, omega_response_im=response_omega[k].imag,
                                     c_re=ck.real, c_im=ck.imag, coeff_re=coeff.real, coeff_im=coeff.imag))
    if len(rows) != 530:
        raise ValueError(f"Unexpected expansion table size: {len(rows)}")
    output.parent.mkdir(parents=True, exist_ok=True)
    with output.open("w", encoding="utf-8", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=rows[0], lineterminator="\n")
        writer.writeheader()
        for row in rows:
            writer.writerow({k: format(v, ".17g") if isinstance(v, (float, np.floating)) else v
                             for k, v in row.items()})


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("baseline", type=Path, help="repository root directory containing repro/ (or zip archive)")
    parser.add_argument("script", type=Path, help="path to src/diagnostic.py or src/angular_check.py")
    parser.add_argument("output_csv", type=Path)
    args = parser.parse_args()
    with TemporaryDirectory(prefix="mix_coefficients_") as scratch:
        os.environ.setdefault("NUMBA_CACHE_DIR", str(Path(scratch) / "numba"))
        os.environ.setdefault("QNMCACHEDIR", str(Path(scratch) / "qnm"))
        export(args.baseline, args.script, args.output_csv)


if __name__ == "__main__":
    main()
