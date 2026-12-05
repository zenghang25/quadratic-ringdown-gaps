"""Rebuild the optional inputs for sector_holdout.py from the pinned ExtCCE records.

Use Python 3.12 with the same sxs and qnm versions as prepare_extcce.py.
The precomputed inputs allow the experiment itself to run offline using NumPy.
"""
import argparse
import concurrent.futures
import hashlib
import json
import re
import tempfile
from pathlib import Path

import numpy as np

from prepare_extcce import extract, read_url

HERE = Path(__file__).resolve().parent
DATA = HERE / "data"


def lower_record(high):
    """Find the second-highest Cauchy resolution at the identical worldtube."""
    record = json.loads(read_url(f"https://zenodo.org/api/records/{high['record']}"))
    if str(record["id"]) != str(high["record"]):
        raise ValueError("Pinned record ID changed")
    files = {item["key"]: item for item in record["files"]}
    levels = []
    for key in files:
        match = re.fullmatch(r"Lev(\d+)/rhOverM_BondiCce_R(\d+)_CoM.h5", key)
        if match and int(match[2]) == high["radius"] and int(match[1]) < high["lev"]:
            levels.append((int(match[1]), key))
    level, wave = max(levels)
    if level != high["lev"] - 1:
        raise ValueError(f"Nonadjacent resolution levels in {high['case']}")
    keys = {"wave.h5": wave, "wave.json": wave[:-2] + "json", "metadata.json": f"Lev{level}/metadata.json"}
    sources = {}
    for name, key in keys.items():
        item = files[key]
        method, value = item["checksum"].split(":")
        if method != "md5":
            raise ValueError(f"Unexpected checksum method for {key}")
        sources[name] = {"key": key, "url": item["links"]["self"], "md5": value}
    return {"case": high["case"], "resolution": "lower", "lev": level, "radius": high["radius"],
            "record": record["id"], "doi": record["doi"], "creator": "SXS Collaboration",
            "license": record["metadata"]["license"]["id"], "files": sources}


def cache_file(entry, name, raw_cache, existing):
    info = entry["files"][name]
    relative = Path(entry["case"] + "_" + entry["resolution"]) / name
    path = raw_cache / relative
    for candidate in (path, existing / relative if existing else None):
        if candidate is not None and candidate.is_file():
            content = candidate.read_bytes()
            if hashlib.md5(content).hexdigest() == info["md5"]:
                if candidate != path:
                    path.parent.mkdir(parents=True, exist_ok=True)
                    path.write_bytes(content)
                return path
    content = read_url(info["url"])
    if hashlib.md5(content).hexdigest() != info["md5"]:
        raise ValueError(f"Raw checksum mismatch: {relative}")
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_bytes(content)
    return path


def acquire(high, known, cache, existing):
    low = known.get((high["case"], "lower")) or lower_record(high)
    if low["lev"] != high["lev"] - 1 or low["radius"] != high["radius"]:
        raise ValueError(f"Resolution/worldtube mismatch for {high['case']}")
    cache_file(high, "metadata.json", cache, existing)
    for name in ("metadata.json", "wave.h5", "wave.json"):
        cache_file(low, name, cache, existing)
    return high, low


def build(cache, existing, output):
    import qnm
    import sxs

    pins = json.loads((DATA / "extcce" / "sources.json").read_text(encoding="utf-8"))["records"]
    known = {(row["case"], row["resolution"]): row for row in pins}
    locations = known.copy()
    released = DATA / "sector_holdout_inputs.json"
    if released.is_file():
        # A complete raw cache and the packaged manifest permit an offline rebuild.
        for row in json.loads(released.read_text(encoding="utf-8"))["records"]:
            if row["resolution"] == "lower":
                keys = ("case", "resolution", "lev", "radius", "record", "doi", "license", "files")
                locations.setdefault((row["case"], "lower"), {key: row[key] for key in keys})
    highs = [row for row in pins if row["resolution"] == "high"]
    with concurrent.futures.ThreadPoolExecutor(max_workers=3) as pool:
        jobs = [pool.submit(acquire, row, locations, cache, existing) for row in highs]
        pairs = [job.result() for job in jobs]
    extra, records = {}, []
    with tempfile.TemporaryDirectory() as temporary:
        temporary = Path(temporary)
        for high, low in pairs:
            extract(low, cache, temporary)
            for entry in (high, low):
                case, lev = entry["case"], entry["resolution"]
                built = temporary / entry["extract"] if lev == "lower" else DATA / "extcce" / entry["extract"]
                path = cache / (case + "_" + lev) / "metadata.json"
                meta = json.loads(path.read_text(encoding="utf-8"))
                masses = [meta.get(f"reference_mass{i}", meta.get(f"relaxed_mass{i}")) for i in (1, 2)]
                ratio = max(masses) / min(masses)
                with np.load(built) as src:
                    spin = float(src["spin"])
                    modes = [tuple(x) for x in src["modes"]]
                    h22 = src["h"][:, modes.index((2, 2))]
                    h44 = src["h"][:, modes.index((4, 4))]
                    if lev == "lower":
                        if (case, lev) in known:
                            with np.load(DATA / "extcce" / entry["extract"]) as archived:
                                for key in ("t", "h", "spin", "remnant", "omega"):
                                    if not np.allclose(src[key], archived[key], rtol=1e-10, atol=1e-12):
                                        raise ArithmeticError(f"Mismatch on pre-existing lower resolution {case}/{key}")
                        else:
                            extra[case + "_h22"] = h22
                            extra[case + "_h44"] = h44
                            extra[case + "_omega"] = src["omega"][[0, 1, 4, 2, 3]]
                            if "t" in extra and not np.array_equal(src["t"], extra["t"]):
                                raise ValueError("Time grids differ")
                            extra["t"] = src["t"]
                    additional = {}
                    for name, l, m, n in (("442", 4, 4, 2), ("540", 5, 4, 0)):
                        omega = qnm.modes_cache(s=-2, l=l, m=m, n=n)(a=spin)[0]
                        additional[name] = [float(omega.real), float(omega.imag)]
                    records.append({"case": case, "resolution": lev, "lev": entry["lev"], "radius": entry["radius"],
                                    "q_reference": ratio, "q_family": round(ratio), "remnant": float(src["remnant"]),
                                    "mass_scale": sum(masses), "spin": spin, "omega_extra": additional,
                                    "peak_coordinate": entry["peak_coordinate"], "record": entry["record"],
                                    "doi": entry["doi"], "license": entry["license"], "files": entry["files"]})
    output.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(output / "sector_holdout_lower.npz", **extra)
    payload = {"normalization": "Stored strains are r h_lm/M_ref. For the test multiply every mode by M_ref/M_f.",
               "extra_omega": "s=-2 prograde Kerr frequencies, exp(-i omega u), remnant-mass units.",
               "extra_lower_omega_order": ["220", "221", "222", "440", "441"],
               "extraction": "Same inertial-frame conversion, DC-subtracted |h22| peak, and resampling as prepare_extcce.py.",
               "qnm": qnm.__version__, "sxs": sxs.__version__, "records": records}
    (output / "sector_holdout_inputs.json").write_text(json.dumps(payload, indent=2) + "\n", encoding="utf-8")
    print(f"Saved metadata/frequencies for {len(records)} extractions and eight additional paired-mode extracts.")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--cache", type=Path, required=True, help="Directory for checksum-verified raw files")
    parser.add_argument("--existing-cache", type=Path, help="Optional cache from prepare_extcce.py to read")
    parser.add_argument("--output", type=Path, default=DATA)
    args = parser.parse_args()
    build(args.cache, args.existing_cache, args.output)
