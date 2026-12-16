"""Audit only reviewed Git assets. Run --write explicitly for a model release."""

import hashlib
import json
from pathlib import Path
import subprocess
import sys
import zipfile

ROOT = Path(__file__).resolve().parents[1]
FOLDER = "aetheris_microbrains/memory/store/neuro_brains/"
INDEX = ROOT / "aetheris_microbrains/bundled_models.json"


def checksum(name, data):
    if name.endswith(".json"):
        data = json.dumps(json.loads(data), sort_keys=True).encode()
    return hashlib.sha256(data).hexdigest()


def main():
    tracked = subprocess.check_output(["git", "ls-files", "--", FOLDER], cwd=ROOT, text=True)
    files = {
        path[len(FOLDER) :]: checksum(path, (ROOT / path).read_bytes())
        for path in tracked.splitlines()
    }
    if not files or any("/" in key or key.endswith(".manifest.json") for key in files):
        raise SystemExit("Empty or invalid bundled model inventory")
    for key in files:
        if key.endswith("_meta.json"):
            metadata = json.loads((ROOT / FOLDER / key).read_bytes())
            name = key.removesuffix("_meta.json")
            if (
                metadata["name"] != name
                or files[name + "_weights.npz"] != metadata["weights_sha256"]
            ):
                raise SystemExit("Mismatched model: " + name)
    if sys.argv[1:] == ["--write"]:
        INDEX.write_text(json.dumps(files, indent=2, sort_keys=True) + "\n", encoding="utf8")
    if files != json.loads(INDEX.read_bytes()):
        raise SystemExit("Bundled assets changed. Review before updating the index.")
    for arg in sys.argv[1:]:
        if arg.endswith(".whl"):
            with zipfile.ZipFile(arg) as wheel:
                actual = {
                    k[len(FOLDER) :]: checksum(k, wheel.read(k))
                    for k in wheel.namelist()
                    if k.startswith(FOLDER)
                }
                if actual != files:
                    raise SystemExit("Wheel contains unexpected or missing model data")
    print("Verified", len(files), "bundled assets")


if __name__ == "__main__":
    main()
