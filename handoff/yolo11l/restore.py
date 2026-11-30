"""Reassemble the verified YOLO11l ZIP; optional argument overrides the Mac inbox path."""
import hashlib
import lzma
import os
import sys
import tempfile
from pathlib import Path

BUNDLE_SHA256 = "b1f9efde2cf3a67c23090c634cb87e88075e686bc55c5bbba19037649368923c"
BUNDLE_BYTES = 204092500
PARTS = 43
HERE = Path(__file__).resolve().parent


def restore(destination):
    destination.parent.mkdir(parents=True, exist_ok=True)
    if destination.exists():
        with destination.open("rb") as existing:
            if digest(existing) == BUNDLE_SHA256:
                print(destination)
                return
        raise FileExistsError(f"Different file already exists: {destination}")

    decoder = lzma.LZMADecompressor()
    checksum = hashlib.sha256()
    total = 0
    with tempfile.NamedTemporaryFile(dir=destination.parent, delete=False) as out:
        temp = Path(out.name)
    try:
        with temp.open("wb") as out:
            for number in range(PARTS):
                with (HERE / "parts" / f"bundle.xz.{number:03d}").open("rb") as part:
                    for chunk in iter(lambda: part.read(1 << 18), b""):
                        raw = decoder.decompress(chunk)
                        out.write(raw)
                        checksum.update(raw)
                        total += len(raw)
        if not decoder.eof or decoder.unused_data or total != BUNDLE_BYTES or checksum.hexdigest() != BUNDLE_SHA256:
            raise ValueError("Result bundle failed size or SHA-256 verification.")
        os.replace(temp, destination)
    finally:
        if temp.exists():
            temp.unlink()
    print(destination)


def digest(stream):
    checksum = hashlib.sha256()
    for chunk in iter(lambda: stream.read(1 << 20), b""):
        checksum.update(chunk)
    return checksum.hexdigest()


if __name__ == "__main__":
    inbox = Path.home() / "Library/Application Support/TD-Satellite/task123-inbox"
    target = Path(sys.argv[1]).expanduser() if len(sys.argv) == 2 else inbox / "yolo11l_transfer.zip"
    if len(sys.argv) > 2:
        raise SystemExit("usage: python3 restore.py [destination.zip]")
    restore(target)
