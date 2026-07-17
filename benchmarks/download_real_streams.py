#!/usr/bin/env python3
"""Download and verify the real ANN-Benchmarks streams used by C2*."""

from __future__ import annotations

import argparse
import hashlib
import os
import urllib.request
from dataclasses import dataclass
from pathlib import Path
from typing import Dict


@dataclass(frozen=True)
class DatasetSource:
    filename: str
    url: str
    sha256: str


SOURCES: Dict[str, DatasetSource] = {
    "glove": DatasetSource(
        filename="glove-25-angular.hdf5",
        url="https://ann-benchmarks.com/glove-25-angular.hdf5",
        sha256="51004cb0ae962159f0db507a51fec2b395de14b166f55976c89f16bd2f8b6391",
    ),
    "lastfm": DatasetSource(
        filename="lastfm-64-dot.hdf5",
        url="https://ann-benchmarks.com/lastfm-64-dot.hdf5",
        sha256="2bb2886857b01fabf939fcb7478717cd9ecf03b3fa66f0f0bef325f510ce38fd",
    ),
}


def sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for block in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def download(source: DatasetSource, directory: Path) -> Path:
    directory.mkdir(parents=True, exist_ok=True)
    destination = directory / source.filename
    if destination.is_file() and sha256(destination) == source.sha256:
        print("verified", destination)
        return destination
    if destination.exists():
        raise RuntimeError("existing file has the wrong checksum: %s" % destination)
    temporary = destination.with_suffix(destination.suffix + ".part")
    if temporary.exists():
        raise RuntimeError("remove or inspect incomplete download before retrying: %s" % temporary)
    print("downloading", source.url)
    try:
        urllib.request.urlretrieve(source.url, temporary)
        actual = sha256(temporary)
        if actual != source.sha256:
            raise RuntimeError("checksum mismatch for %s: %s" % (source.filename, actual))
        os.replace(temporary, destination)
    except Exception:
        if temporary.exists():
            print("incomplete download retained at", temporary)
        raise
    print("verified", destination)
    return destination


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("datasets", nargs="*", metavar="DATASET")
    parser.add_argument("--directory", type=Path, default=Path(__file__).parent / "data")
    args = parser.parse_args()
    names = args.datasets or sorted(SOURCES)
    unknown = sorted(set(names).difference(SOURCES))
    if unknown:
        parser.error("unknown datasets: %s" % ", ".join(unknown))
    for name in names:
        download(SOURCES[name], args.directory)


if __name__ == "__main__":
    main()
