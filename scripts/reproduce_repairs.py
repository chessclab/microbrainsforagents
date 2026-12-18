"""Run explicitly reviewed development cases in a local, pinned Docker image."""

import argparse
import hashlib
import io
import json
from pathlib import Path
import re
import subprocess
import tarfile
import tempfile
import uuid
import zipfile


def digest(raw):
    return hashlib.sha256(raw).hexdigest()


def git(*args):
    return subprocess.check_output(["git", "--no-replace-objects", *args], timeout=90)


def run(image, revision, row, heldout):
    # No host mounts. Send Python sources only. Ignore repository pytest configuration.
    archive = git(
        "archive", "--format=zip", revision, "--", "aetheris_microbrains/*.py"
    )
    path = row["selector"].split("::")[0]
    stream = io.BytesIO()
    with (
        zipfile.ZipFile(io.BytesIO(archive)) as src,
        tarfile.open(fileobj=stream, mode="w") as tar,
    ):
        for name in sorted(set(src.namelist()) | {path}):
            if not name.endswith(".py") or ("/tests/" in name and name != path):
                continue
            if (
                not re.fullmatch(r"aetheris_microbrains/[A-Za-z0-9_./-]+", name)
                or ".." in name
            ):
                raise ValueError("invalid input path")
            data = heldout if name == path else src.read(name)
            item = tarfile.TarInfo(name)
            item.size = len(data)
            tar.addfile(item, io.BytesIO(data))
    name = "mb-review-" + uuid.uuid4().hex
    cmd = [
        "docker",
        "run",
        "--rm",
        "--pull=never",
        "--name",
        name,
        "-i",
        "--network=none",
        "--read-only",
        "--cap-drop=ALL",
        "--security-opt=no-new-privileges",
        "--user=65534:65534",
        "--memory=1g",
        "--cpus=1",
        "--pids-limit=64",
        "--tmpfs=/tmp:rw,nosuid,nodev,size=256m",
        "--workdir=/tmp",
        "--env=HOME=/tmp",
        "--env=AETHERIS_STATE_DIR=/tmp/state",
        "--env=PYTEST_DISABLE_PLUGIN_AUTOLOAD=1",
        "--env=OPENBLAS_NUM_THREADS=1",
        "--entrypoint=sh",
        image,
        "-c",
        'tar xf - && exec python -B -m pytest -c /dev/null -p no:cacheprovider --tb=short -q "$1"',
        "review",
        row["selector"],
    ]
    try:
        with tempfile.TemporaryFile() as logs:
            result = subprocess.run(
                cmd,
                input=stream.getvalue(),
                stdout=logs,
                stderr=subprocess.STDOUT,
                timeout=120,
            )
            logs.seek(0)
            output = logs.read(1_000_000)
    except subprocess.TimeoutExpired:
        subprocess.run(["docker", "rm", "-f", name], check=False, timeout=15)
        return "build_failure", None
    if result.returncode == 0 and re.search(rb"\b1 passed\b", output):
        return "passed", None
    if result.returncode == 1 and re.search(rb"\b1 failed\b", output):
        errors = [
            line.strip() for line in output.splitlines() if line.startswith(b"E ")
        ]
        if errors:
            return "failed", digest(b"\n".join(errors))
    return "build_failure", None


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--cases", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument(
        "--image",
        required=True,
        help="Local sha256 image ID with reviewed test dependencies",
    )
    parser.add_argument("--execute-reviewed-tests", action="store_true")
    args = parser.parse_args()
    if not re.fullmatch("sha256:[0-9a-f]{64}", args.image):
        parser.error("pinned image ID required")
    rows = [json.loads(line) for line in args.cases.read_bytes().splitlines()]
    for row in rows:
        fix, parent = row["fix"], row["parent"]
        if not (
            row["development"] is True
            and re.fullmatch("[0-9a-f]{40}", fix)
            and git("show", "-s", "--format=%P", fix).decode().strip() == parent
        ):
            parser.error("reviewed single-parent development fixtures required")
        selector = row["selector"]
        if not re.fullmatch(
            r"aetheris_microbrains/tests/[\w/]+\.py::test_\w+", selector
        ):
            parser.error("unexpected selector")
        if (
            digest(git("show", fix + ":" + selector.split("::")[0]))
            != row["test_sha256"]
        ):
            parser.error("test digest mismatch")
    if not args.execute_reviewed_tests:
        print(json.dumps(dict(dry_run=True, cases=len(rows))))
        return
    root = Path.cwd().resolve()
    dest = args.out.resolve()
    if not dest.is_relative_to(root):
        parser.error("output must be inside workspace")
    dest.mkdir()

    def save(name, data):
        path = dest / name
        path.write_bytes(data)
        return dict(path=path.relative_to(root).as_posix(), sha256=digest(data))

    lock = save("image.lock", args.image.encode())
    with (dest / "review.jsonl").open("x", encoding="utf8") as output:
        for row in rows:
            row.update(lock=lock, runs=[], signature=None)
            heldout = git("show", row["fix"] + ":" + row["selector"].split("::")[0])
            for revision in [row["parent"], row["fix"]] * 2:
                status, signature = run(args.image, revision, row, heldout)
                if revision == row["parent"] and row["signature"] is None:
                    row["signature"] = signature
                uid = uuid.uuid4().hex
                receipt = dict(
                    id=uid,
                    revision=revision,
                    status=status,
                    signature=signature,
                    lock_sha256=lock["sha256"],
                    test_sha256=row["test_sha256"],
                    selector=row["selector"],
                    disposable=True,
                    offline=True,
                    credential_free=True,
                    bounded=True,
                )
                row["runs"].append(
                    save(uid + ".json", json.dumps(receipt, sort_keys=True).encode())
                )
            output.write(json.dumps(row) + "\n")
            output.flush()


if __name__ == "__main__":
    main()
