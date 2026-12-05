"""Fetch checksum-verified SXS ExtCCE strains and extract merger-centered modes.

Python 3.12. The optional raw-data rebuild requires sxs, qnm, numpy and scipy.
The main experiments use the supplied extracts and require no network access.
"""

import argparse
import concurrent.futures
import hashlib
import json
import re
import tempfile
import time
import urllib.request
from pathlib import Path

HERE = Path(__file__).resolve().parent
RECORDS = dict(zip(("0001", "0002", "0003", "0004", "0005", "0006", "0007", "0010", "0011", "0012"),
                   (4734835, 4734901, 4734941, 4735037, 4735070, 4735114, 4735162, 4735321, 4735373, 4735423)))
MODELS = [(2, 2, 0), (2, 2, 1), (4, 4, 0), (4, 4, 1), (2, 2, 2),
          (2, 1, 0), (3, 3, 0), (3, 2, 0), (4, 3, 0)]


def read_url(url):
    for attempt in range(4):
        try:
            with urllib.request.urlopen(url, timeout=45) as resp:
                return resp.read()
        except OSError:
            if attempt == 3:
                raise
            time.sleep(1 + 2 * attempt)


def download(case, cache, record):
    entry = json.loads(read_url(f"https://zenodo.org/api/records/{record}"))
    files = {f["key"]: f for f in entry["files"]}
    candidates = []
    for key in files:
        match = re.fullmatch(r"Lev(\d+)/rhOverM_BondiCce_R(\d+)_CoM.h5", key)
        if match:
            candidates.append((int(match[1]), int(match[2]), key))
    highest = max(level for level, _, _ in candidates)
    levels = [highest]
    if case in ("0001", "0010"):
        levels.append(max(level for level, _, _ in candidates if level < highest))
    entries = []
    for j, level in enumerate(levels):
        # The SXS catalogue recommends the second-smallest worldtube radius.
        selected = sorted((radius, key) for lev, radius, key in candidates if lev == level)
        radius, strain_key = selected[1]
        subset = "high" if j == 0 else "lower"
        folder = cache / (case + "_" + subset)
        folder.mkdir(parents=True, exist_ok=True)
        details = {}
        for name, key in (("wave.h5", strain_key), ("wave.json", strain_key[:-2] + "json"),
                          ("metadata.json", f"Lev{level}/metadata.json")):
            item = files[key]
            path = folder / name
            expected = item["checksum"].split(":")[1]
            if not path.exists() or hashlib.md5(path.read_bytes()).hexdigest() != expected:
                contents = read_url(item["links"]["self"])
                if hashlib.md5(contents).hexdigest() != expected:
                    raise ValueError(f"Checksum mismatch: {key}")
                path.write_bytes(contents)
            details[name] = {"key": key, "url": item["links"]["self"], "md5": expected}
        entries.append({"case": case, "resolution": subset, "lev": level, "radius": radius,
                        "record": entry["id"], "doi": entry["doi"], "creator": "SXS Collaboration",
                        "license": entry["metadata"]["license"]["id"], "files": details})
    return entries


def extract(entry, cache, output):
    import numpy as np
    import qnm
    import sxs
    from scipy.interpolate import CubicSpline
    from scipy.optimize import minimize_scalar

    folder = cache / (entry["case"] + "_" + entry["resolution"])
    metadata = json.loads((folder / "metadata.json").read_text())
    mf = float(metadata["remnant_mass"])
    chi = float(np.linalg.norm(metadata["remnant_dimensionless_spin"]))
    mass_scale = sum(metadata.get(f"reference_mass{i}", metadata.get(f"relaxed_mass{i}")) for i in (1, 2))
    # Decode the stored rotating-frame compression and explicitly recover the inertial strain.
    from sxs.waveforms.format_handlers import rotating_paired_xor_multishuffle_bzip2 as rpxmb
    w = rpxmb.load(str(folder / "wave.h5"), transform_to_inertial=True)
    t = np.asarray(w.t)
    h = np.asarray(w.data)
    modes = [(l, m) for l in range(2, 5) for m in range(-l, l + 1)]
    h = h[:, [w.index(l, m) for l, m in modes]]
    i22 = modes.index((2, 2))
    # Subtract the constant late-time asymptotic offset in h22 (BMS frame/memory offset)
    # strictly when locating the merger peak, while preserving the unmodified CCE strain h.
    tail = t > t[-1] - 50.0
    dc22 = np.mean(h[tail, i22])
    valid = np.flatnonzero((t > t[0] + 200.0) & (t < t[-1] - 150.0))
    pos = valid[np.argmax(np.abs(h[valid, i22] - dc22))]
    spline = CubicSpline(t, h, axis=0)
    peak = float(minimize_scalar(lambda a: -abs(spline(a)[i22] - dc22),
                                 bounds=(t[pos - 1], t[pos + 1]), method="bounded").x)
    if abs(spline(peak)[i22] - dc22) < 0.20:
        raise ValueError(f"Suspiciously small DC-subtracted |h22| peak for {entry['case']}")
    u = np.arange(-5.0, 124.0001, 0.125)
    coord = peak + u * mf / mass_scale
    if coord.min() < t.min() or coord.max() > t.max():
        raise ValueError("Waveform extract would require extrapolation")
    freqs, slopes = [], []
    for l, m, n in MODELS:
        family = qnm.modes_cache(s=-2, l=l, m=m, n=n)
        freqs.append(family(a=chi)[0])
        slopes.append((family(a=chi + 1e-4)[0] - family(a=chi - 1e-4)[0]) / 2e-4)
    name = f"ext_{entry['case']}_{entry['resolution']}.npz"
    np.savez_compressed(output / name, t=u, h=spline(coord), modes=np.array(modes),
                        omega=freqs, domega=slopes, spin=chi, remnant=mf)
    entry.update({"extract": name, "remnant_mass": mf, "spin": chi, "mass_scale": mass_scale,
                  "peak_coordinate": peak,
                  "peak_h22_dc_real": float(dc22.real), "peak_h22_dc_imag": float(dc22.imag),
                  "sxs_version": sxs.__version__, "qnm_version": qnm.__version__})
    print(f"Extracted {name}: chi={chi:.5f} peak={peak:.3f} |dc22|={abs(dc22):.4e}", flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--cache", type=Path, default=Path(tempfile.gettempdir()) / "extcce-ringdown-waveforms")
    parser.add_argument("--download-only", action="store_true")
    parser.add_argument("--offline", action="store_true",
                        help="Verify and rebuild from existing sources.json and local --cache without network access.")
    args = parser.parse_args()
    args.cache.mkdir(parents=True, exist_ok=True)
    out = HERE / "data" / "extcce"
    out.mkdir(parents=True, exist_ok=True)
    manifest_file = out / "sources.json"
    cached = out / "pinned.json"
    if args.offline and manifest_file.is_file():
        entries = json.loads(manifest_file.read_text(encoding="utf-8"))["records"]
        for entry in entries:
            folder = args.cache / (entry["case"] + "_" + entry["resolution"])
            for name, info in entry["files"].items():
                path = folder / name
                if not path.is_file() or hashlib.md5(path.read_bytes()).hexdigest() != info["md5"]:
                    raise ValueError(f"Missing or checksum-mismatched cached file: {path}")
    else:
        records = RECORDS if not cached.exists() else json.loads(cached.read_text())
        with concurrent.futures.ThreadPoolExecutor(max_workers=3) as pool:
            futures = [pool.submit(download, case, args.cache, record) for case, record in records.items()]
            entries = [entry for future in futures for entry in future.result()]
        (args.cache / "downloads.json").write_text(json.dumps(entries, indent=2), encoding="utf-8")
    if not args.download_only:
        for entry in entries:
            extract(entry, args.cache, out)
        if not args.offline:
            cached.write_text(json.dumps({e["case"]: e["record"] for e in entries}, indent=2), encoding="utf-8")
        manifest_file.write_text(json.dumps({
            "modes_omega": MODELS,
            "derivation": ("CoM-corrected full CCE strain, inertial frame, l=2..4, centered on the peak of "
                           "|h22 - h22_late| (subtracting the final 50 M mean solely for peak location) and "
                           "resampled in remnant-mass time units."),
            "records": entries,
        }, indent=2) + "\n", encoding="utf-8")
