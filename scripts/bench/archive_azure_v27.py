"""Preserve the exact V27 checkpoint, prior, profile and Azure results."""

import hashlib
import json
from pathlib import Path
from zipfile import ZIP_DEFLATED, ZipFile

bench = Path("experiment_logs/serving/policy_bench")
src = bench / "servegen_v27"
dest = src / "azure_snapshot"


def preserve(name, data):
    target = dest / name
    target.parent.mkdir(parents=True, exist_ok=True)
    if not target.exists():
        with target.open("xb") as stream:
            stream.write(data)
    if target.read_bytes() != data:
        raise ValueError(f"changed reference {name}")


def archive():
    lock = json.loads((src / "old/external_lock.json").read_text())
    for key, path in (
        ("model", src / "final.json"),
        ("profile", bench / "servegen_v16/comparison/external_profile.json"),
        ("prior", bench / "servegen_v5/prior.json"),
    ):
        data = path.read_bytes()
        if hashlib.sha256(data).hexdigest() != lock[key]:
            raise ValueError("stale baseline")
        preserve(path.name, data)
    preserve("external_lock.json", (src / "old/external_lock.json").read_bytes())
    for name, folder in (("old", src / "old"), ("fresh", src / "fresh/V27")):
        if (folder / "actor.json").read_bytes() != (src / "final.json").read_bytes():
            raise ValueError("wrong checkpoint")
        rows = (folder / "external.csv").read_bytes().splitlines(keepends=True)
        subset = [r for r in rows if b",azure_full," in r]
        if len(subset) != 2:
            raise ValueError("missing Azure results")
        preserve(name + "/azure.csv", rows[0] + b"".join(subset))
        for level in ("low", "high"):
            label = "azure_full_" + level
            raw = folder / "external" / label / "results" / (label + "_s1_V27.json")
            preserve(name + "/" + raw.name, raw.read_bytes())
    files = [
        p for p in sorted(dest.rglob("*")) if p.is_file() and p.name != "SHA256SUMS"
    ]
    manifest = "".join(
        f"{hashlib.sha256(p.read_bytes()).hexdigest()}  {p.relative_to(dest)}\n"
        for p in files
    )
    preserve("SHA256SUMS", manifest.encode())
    path = src / "azure_snapshot.zip"
    if not path.exists():
        with ZipFile(path, "x", compression=ZIP_DEFLATED) as z:
            for p in files + [dest / "SHA256SUMS"]:
                z.write(p, p.relative_to(dest))
    with ZipFile(path) as z:
        for p in files + [dest / "SHA256SUMS"]:
            if z.read(str(p.relative_to(dest))) != p.read_bytes():
                raise ValueError("broken snapshot")


if __name__ == "__main__":
    archive()
