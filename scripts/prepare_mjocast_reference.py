#!/usr/bin/env python3
"""Prepare the pinned MJOcast reference outside the SALMON source tree."""
import argparse
import logging
import os
from pathlib import Path
import sys
import tempfile
import urllib.request

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from salmon.modules.mjo.mjocast import SOURCE_HASHES, UPSTREAM_COMMIT, prepare_reference
from salmon.utils.config import load_global_config


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--source-dir", type=Path, help="Existing upstream Observations directory; otherwise download")
    parser.add_argument("--dest", type=Path, help="Override mjo.reference_dir from salmon_config.yaml")
    args = parser.parse_args()
    destination = args.dest or load_global_config().get("mjo", {}).get("reference_dir")
    if not destination or "$" in str(destination):
        parser.error("Set mjo.reference_dir (and DATADIR), or supply --dest")
    logging.basicConfig(level=logging.INFO)
    if args.source_dir:
        path = prepare_reference(args.source_dir, destination)
    else:
        os.makedirs(destination, exist_ok=True)
        with tempfile.TemporaryDirectory(prefix="mjocast-source-", dir=destination) as source:
            for name in SOURCE_HASHES:
                url = (f"https://raw.githubusercontent.com/WillyChap/MJOcast/{UPSTREAM_COMMIT}"
                       f"/MJOcast/Observations/{name}")
                logging.info("Downloading pinned reference %s", name)
                urllib.request.urlretrieve(url, Path(source) / name)
            path = prepare_reference(source, destination)
    logging.info("Prepared MJOcast reference: %s", path)


if __name__ == "__main__":
    main()
