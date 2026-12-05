"""Rebuild the short, attributed SXS waveform extracts used in pilot.py.

Run with Python 3.12, numpy, scipy, qnm and h5py. With --cache, existing
raw files are checked against the repository's published MD5 checksums.
"""

import argparse
import hashlib
import json
import re
import tempfile
import urllib.request
from pathlib import Path

import h5py
import numpy as np
import qnm
from scipy.interpolate import CubicSpline
from scipy.optimize import minimize_scalar


HERE = Path(__file__).resolve().parent
CCE_RECORD = "https://zenodo.org/records/15086488"
STRAIN_RECORD = "https://zenodo.org/records/1215528"
SXS_API = "https://zenodo.org/api/records/1215528/files/SXS:BBH:0305/Lev6"
DATASETS = {
    "0305": (
        ("SXS_0305_full.h5", SXS_API + "/rhOverM_Asymptotic_GeometricUnits_CoM.h5/content",
         "287f9cf45c3fede8db7154fcd9ffd51c"),
        ("SXS_0305_meta.json", SXS_API + "/metadata.json/content",
         "a12bdea8cdc64fdde6917c34674413c8"),
    ),
}
for identifier, radius, strain_md5, meta_md5 in [
    ("2420", "0207", "9b33b4f9284a48ce6219c370dd87f31d", "e2e7b67609fcd2bacd401ae5fb644eef"),
    ("2423", "0219", "3dcac6661afeedc78f0a107eb5061448", "3ba479c44dd418a10c593a94858db24c"),
]:
    prefix = f"SXS_BBH_{identifier}_"
    strain = prefix + f"rhOverM_BondiCce_R{radius}_superrest_mass_aspect_contribution.h5"
    meta = prefix + "metadata.txt"
    DATASETS[identifier] = tuple(
        (name, f"{CCE_RECORD}/files/{name}?download=1", digest)
        for name, digest in [(strain, strain_md5), (meta, meta_md5)]
    )


def raw_file(cache, source):
    name, url, digest = source
    target = cache / name
    if not target.exists():
        # Download to a temporary file so an interruption cannot publish a partial copy.
        with tempfile.NamedTemporaryFile(delete=False, dir=cache) as tmp:
            part = Path(tmp.name)
        try:
            urllib.request.urlretrieve(url, part)
            with part.open("rb") as f:
                if hashlib.file_digest(f, "md5").hexdigest() != digest:
                    raise ValueError(f"Checksum mismatch for {url}")
            part.replace(target)
        finally:
            part.unlink(missing_ok=True)
    with target.open("rb") as f:
        if hashlib.file_digest(f, "md5").hexdigest() != digest:
            raise ValueError(f"Checksum mismatch for cached {target}")
    return target


def read_parameters(path, identifier):
    if identifier == "0305":
        meta = json.loads(path.read_text(encoding="utf-8"))
        return (meta["remnant_mass"], np.linalg.norm(meta["remnant_dimensionless_spin"]),
                meta["relaxed_mass1"] + meta["relaxed_mass2"])
    raw = path.read_text(encoding="utf-8")

    def numbers(key):
        match = re.search(r"^" + re.escape(key) + r"\s*=\s*([^\r\n]+)", raw, re.MULTILINE)
        return [float(x) for x in match.group(1).split(",")]

    return (numbers("remnant-mass")[0], np.linalg.norm(numbers("remnant-dimensionless-spin")),
            numbers("reference-mass1")[0] + numbers("reference-mass2")[0])


def qnm_table(spin):
    # Dimensionless Kerr frequencies M_f * omega, with Im(omega)<0.
    # Finite differences are used only for the local spin nuisance direction.
    labels = [(2, 2, 0), (2, 2, 1), (4, 4, 0), (4, 4, 1)]
    step = 1e-4
    frequencies, derivatives = [], []
    for ell, m, n in labels:
        mode = qnm.modes_cache(s=-2, l=ell, m=m, n=n)
        frequencies.append(mode(a=float(spin))[0])
        derivatives.append((mode(a=float(spin + step))[0] - mode(a=float(spin - step))[0]) / (2 * step))
    return np.array(frequencies + [2 * frequencies[0]]), np.array(derivatives + [2 * derivatives[0]])


def build_extract(identifier, cache, output):
    sources = DATASETS[identifier]
    strain, metadata = [raw_file(cache, source) for source in sources]
    remnant, spin, mass_scale = read_parameters(metadata, identifier)
    # Times are stored in units of M_f relative to the peak of |h22|.
    time = np.arange(-4.0, 124.0001, 0.125)
    with h5py.File(strain) as hdf:
        group = hdf["Extrapolated_N2.dir"] if identifier == "0305" else hdf
        # Exclude initial junk radiation (if present) and require at least 130 M of post-peak ringdown.
        h22 = group["Y_l2_m2.dat"][:]
        t_raw = h22[:, 0]
        z = h22[:, 1] + 1j * h22[:, 2]
        dc22 = np.mean(z[t_raw > t_raw[-1] - 50.0])
        min_start = t_raw[0] + (500.0 if identifier == "0305" else 50.0)
        valid = (t_raw > min_start) & (t_raw < t_raw[-1] - 130.0)
        peak = np.flatnonzero(valid)[int(np.argmax(np.abs(z[valid] - dc22)))]
        peak_spline = CubicSpline(t_raw, z)
        t_peak = float(minimize_scalar(lambda a: -abs(peak_spline(a) - dc22), method="bounded",
                                       bounds=(t_raw[peak - 1], t_raw[peak + 1])).x)
        if abs(peak_spline(t_peak) - dc22) < 0.30:
            raise ValueError(f"Suspiciously small |h22| merger peak for SXS:BBH:{identifier}")
        times = t_peak + time * remnant / mass_scale
        series = {}
        for ell in (2, 4):
            samples = group[f"Y_l{ell}_m{ell}.dat"][:]
            if times[0] < samples[0, 0] or times[-1] > samples[-1, 0]:
                raise ValueError("Requested extract extends outside the numerical waveform")
            series[f"h{ell}{ell}"] = CubicSpline(samples[:, 0], samples[:, 1] + 1j * samples[:, 2])(times)
    omega, domega = qnm_table(spin)
    np.savez_compressed(output / f"sxs_{identifier}.npz", t=time, omega=omega, domega=domega,
                        spin=spin, remnant=remnant, **series)
    definition = ("center-of-mass corrected strain, Lev6, extrapolation N2" if identifier == "0305"
                  else "superrest CCE Bondi mass-aspect contribution to strain; excludes null-memory term")
    return {"sxs_id": identifier, "waveform": definition, "mass_unit_factor": mass_scale,
            "remnant_mass": remnant, "remnant_spin": spin, "native_t_peak_h22": t_peak,
            "source": STRAIN_RECORD if identifier == "0305" else CCE_RECORD,
            "authors": "SXS Collaboration (Kidder et al.)" if identifier == "0305" else "M. Giesler et al.",
            "files": [{"name": n, "url": url, "md5": md5} for n, url, md5 in sources],
            "tau_q_in_final_mass_units": float(-1 / omega[-1].imag)}


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--cache", type=Path, default=Path(tempfile.gettempdir()) / "sxs-ringdown-gap-raw")
    args = parser.parse_args()
    args.cache.mkdir(parents=True, exist_ok=True)
    out = HERE / "data"
    out.mkdir(exist_ok=True)
    manifest = {"modifications": "Only h22 and h44 retained, peak-centered and resampled; Kerr frequencies added.",
                "license": "CC BY 4.0, https://creativecommons.org/licenses/by/4.0/",
                "qnm": qnm.__version__, "qnm_paper": "https://arxiv.org/abs/1908.10377",
                "simulations": [build_extract(case, args.cache, out) for case in DATASETS]}
    spins = np.unique(np.r_[np.linspace(0.30, 0.98, 69),
                            [item["remnant_spin"] for item in manifest["simulations"]]])
    curves = []
    for ell, n in [(2, 0), (2, 1), (4, 0), (4, 1), (2, 2)]:
        mode = qnm.modes_cache(s=-2, l=ell, m=ell, n=n)
        curves.append([mode(a=float(a))[0] for a in spins])
    np.savez_compressed(out / "kerr_grid.npz", spin=spins, omega=np.array(curves).T)
    (out / "sources.json").write_text(json.dumps(manifest, indent=2) + "\n", encoding="utf-8")
    for case in manifest["simulations"]:
        print(f"SXS:BBH:{case['sxs_id']}  spin={case['remnant_spin']:.5f}  tau_Q/M_f={case['tau_q_in_final_mass_units']:.4f}")
