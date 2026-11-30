"""Exchange only named result ZIPs through the course team's private GitHub repository."""
import argparse
import json
import os
from pathlib import Path
import subprocess
import tempfile

from zipfile import ZipFile

from three_device_results import COURSE_INPUTS, FILES, RUN_MODELS, check_run, sha

REPO = "Reverie-963/td-satellite-study"
YOLO_TAG = "task123-yolo11l-04ddfb7"


def gh(*args):
    return subprocess.check_output(["gh", *args], encoding="utf-8").strip()


def digest(path):
    with path.open("rb") as stream:
        return "sha256:" + sha(stream)


def asset_info(tag, filename):
    assets = json.loads(gh("release", "view", tag, "-R", REPO, "--json", "assets"))["assets"]
    return next((x for x in assets if x["name"] == filename), None)


def exchange(action, folder, model):
    tag = YOLO_TAG if model == "yolo11l_transfer" else "task123-native640-" + model
    path = folder / (model + ".zip")
    if action == "publish":
        if not path.is_file():
            raise FileNotFoundError(path)
        with ZipFile(path) as z:
            manifest = json.loads(z.read("manifest.json"))
            if (sorted(z.namelist()) != sorted((*FILES, "manifest.json")) or
                    manifest["model"] != model or manifest["inputs"] != COURSE_INPUTS):
                raise ValueError(f"Unexpected result ZIP: {path}")
            check_run(json.loads(z.read("completed.json")), json.loads(z.read("validation.json")), model)
            for name in FILES:
                with z.open(name) as member:
                    if sha(member) != manifest["sha256"][name]:
                        raise ValueError(f"Result checksum failed for {model}/{name}")
        local_digest = digest(path)
        # A published release is authoritative; never replace an existing asset.
        probe = subprocess.run(["gh", "release", "view", tag, "-R", REPO],
                               stdout=subprocess.DEVNULL, stderr=subprocess.PIPE, text=True)
        if probe.returncode:
            if model == "yolo11l_transfer" or "not found" not in probe.stderr.lower():
                raise RuntimeError(probe.stderr.strip())
            gh("release", "create", tag, str(path), "-R", REPO, "--title", model,
               "--notes", local_digest, "--latest=false", "--target", "main")
        remote = asset_info(tag, path.name)
        if remote is None:
            gh("release", "upload", tag, str(path), "-R", REPO)
            remote = asset_info(tag, path.name)
        if not remote or remote.get("digest") != local_digest:
            raise ValueError(f"Remote digest differs from {path}; preserve both versions.")
    else:
        remote = asset_info(tag, path.name)
        if not remote or not (remote.get("digest") or "").startswith("sha256:"):
            raise ValueError(f"Missing published asset or SHA-256: {tag}/{path.name}")
        if not path.exists():
            folder.mkdir(parents=True, exist_ok=True)
            with tempfile.TemporaryDirectory(dir=folder) as tmp:
                gh("release", "download", tag, "-R", REPO, "--pattern", path.name, "--dir", tmp)
                downloaded = Path(tmp)/path.name
                if digest(downloaded) != remote["digest"]:
                    raise ValueError(f"Download checksum failed for {path.name}")
                os.replace(downloaded, path)
        if digest(path) != remote["digest"]:
            raise ValueError(f"Existing {path} differs from the published asset")
    print(tag, remote["digest"], path, flush=True)


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("action", choices=("publish", "get"))
    cli.add_argument("--inbox", type=Path, required=True)
    cli.add_argument("--models", nargs="+", choices=RUN_MODELS, required=True)
    args = cli.parse_args()
    if gh("repo", "view", REPO, "--json", "visibility", "--jq", ".visibility") != "PRIVATE":
        raise SystemExit("Result exchange requires the private course repository")
    for model in args.models:
        exchange(args.action, args.inbox, model)
