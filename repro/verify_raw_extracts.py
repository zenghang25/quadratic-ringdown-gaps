"""Verify the public release checksums and re-decode the archived waveform extracts.

Optional offline audit with the two raw-data cache directories used by the
preparation scripts. The distributed numerical reproduction only needs the extracts.
"""
import argparse
import hashlib
import json
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np

HERE = Path(__file__).resolve().parent


def digest(path, algorithm):
    with path.open("rb") as src:
        return hashlib.file_digest(src, algorithm).hexdigest()


def compare_arrays(rebuilt, supplied):
    with np.load(rebuilt) as fresh, np.load(supplied) as released:
        if set(fresh.files) != set(released.files):
            raise ValueError(f"Key mismatch in {supplied.name}")
        errors = {}
        for key in released.files:
            a, b = fresh[key], released[key]
            if a.shape != b.shape or not np.all(np.isfinite(a)) or not np.all(np.isfinite(b)):
                raise ValueError(f"Invalid array {supplied.name}/{key}")
            magnitude = float(np.max(np.abs(b),initial=0))
            diff = float(np.max(np.abs(a-b),initial=0))
            if diff > 1e-10 * max(1., magnitude):
                raise ValueError(f"Rebuilt array differs: {supplied.name}/{key}, {diff:g}")
            errors[key] = {"bitwise_equal": bool(a.dtype==b.dtype and a.tobytes()==b.tobytes()),
                           "max_abs_difference": diff}
    return {"extract": supplied.name, "supplied_sha256": digest(supplied,"sha256"), "arrays":errors}


def audit(scalar_cache, cce_cache):
    from prepare_data import build_extract
    from prepare_extcce import extract
    records = []
    extracts = []
    data = HERE / "data"
    with TemporaryDirectory() as temp:
        destination = Path(temp)
        scalar = json.loads((data/"sources.json").read_text(encoding="utf-8"))["simulations"]
        cce = json.loads((data/"extcce"/"sources.json").read_text(encoding="utf-8"))["records"]
        for item in scalar:
            for source in item["files"]:
                check = digest(scalar_cache/source["name"],"md5")
                if check != source["md5"]:
                    raise ValueError(f"Source checksum mismatch: {source['name']}")
                records.append({"source":source["url"],"md5":check})
            case = item["sxs_id"]
            build_extract(case,scalar_cache,destination)
            name = f"sxs_{case}.npz"
            extracts.append(compare_arrays(destination/name,data/name))
        for item in cce:
            folder = cce_cache / (item["case"]+"_"+item["resolution"])
            for name, source in item["files"].items():
                check = digest(folder/name,"md5")
                if check != source["md5"]:
                    raise ValueError(f"Source checksum mismatch: {name}")
                records.append({"source":source["url"],"md5":check})
            extract(dict(item),cce_cache,destination)
            name = item["extract"]
            extracts.append(compare_arrays(destination/name,data/"extcce"/name))
    result = {"raw_files":len(records),"extracts":len(extracts),"checksums":records,"waveforms":extracts}
    (HERE/"results"/"raw_verification.json").write_text(json.dumps(result,indent=2)+"\n",encoding="utf-8")
    print(f"Verified {len(records)} repository checksums and re-created {len(extracts)} extracts.")


if __name__=="__main__":
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--scalar-cache",type=Path,required=True)
    parser.add_argument("--cce-cache",type=Path,required=True)
    args=parser.parse_args()
    audit(args.scalar_cache,args.cce_cache)
