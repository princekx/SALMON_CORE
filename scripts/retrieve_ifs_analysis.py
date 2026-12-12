#!/usr/bin/env python3
"""Run only the analysis-history retrieval step from an IFS recipe."""
import argparse
from datetime import datetime
from pathlib import Path
import sys

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from salmon.core.runner import Runner


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("product", choices=("mjo", "eqwaves"))
    parser.add_argument("--date", required=True, type=lambda value: datetime.strptime(value, "%Y-%m-%d"))
    args = parser.parse_args()
    recipe = Path(__file__).resolve().parents[1] / "recipes" / f"{args.product}_ifs.yaml"
    runner = Runner(str(recipe), args.date, model="ifs")
    retrievals = [
        task for task in runner.recipe["tasks"]
        if task["class"] == "RetrieveIFSAnalysisData"
    ]
    if len(retrievals) != 1:
        raise ValueError(f"Expected exactly one IFS analysis retrieval task in {recipe}")
    runner.recipe["tasks"] = retrievals
    runner.run()


if __name__ == "__main__":
    main()
