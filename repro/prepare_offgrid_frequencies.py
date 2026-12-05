"""Optional offline regeneration of the bundled Kerr frequencies for the coverage test.

Run with qnm installed. The Monte Carlo uses the bundled grid and needs no qnm.
Indices 0,...,16 correspond to spin offsets -0.06,...,+0.06 in steps of 0.0075.
"""
from pathlib import Path

import numpy as np

from tdi import KERR

DATA = Path(__file__).resolve().parent / "data" / "extcce"
OFFSETS = (np.arange(17) - 8) * 0.0075


def main():
    import qnm

    values = {"spin_offsets": OFFSETS, "modes": np.array(KERR), "qnm_version": qnm.__version__}
    with np.load(DATA / "search_frequencies.npz") as original:
        for case in ("0001", "0010"):
            with np.load(DATA / f"ext_{case}_high.npz") as source:
                spin = float(source["spin"])
                nominal = source["omega"]
            modes = [qnm.modes_cache(s=-2, l=l, m=m, n=n) for l, m, n in KERR]
            frequencies = np.array([[mode(a=float(spin + offset))[0] for mode in modes]
                                    for offset in OFFSETS])
            frequencies = np.column_stack((frequencies, 2 * frequencies[:, 0]))
            np.testing.assert_allclose(frequencies[::4], original["w_" + case],
                                       rtol=2e-11, atol=1e-12)
            np.testing.assert_allclose(frequencies[8, :-1], nominal, rtol=2e-11, atol=1e-12)
            values["w_" + case] = frequencies
            values["reference_spin_" + case] = spin
    path = DATA / "offgrid_frequencies.npz"
    np.savez_compressed(path, **values)
    print(f"Wrote {path} with qnm {qnm.__version__}.")


if __name__ == "__main__":
    main()
