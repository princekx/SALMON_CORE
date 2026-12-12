#!/usr/bin/env python3
"""Download IFS / AIFS ensemble fields from ECMWF Open Data (no credentials).

Usage: retrieve_ecmwf_open.py <ifs|aifs> <HH: 00|12> [YYYYMMDD] [options]

Only the requested parameters/levels are fetched, using the byte ranges in
each step's .index file, and are written to one GRIB2 file per variable:
``<dest>/<YYYYMMDD>T<HH>00Z-<param>.grib2``. Files are validated with
``grib_count`` and moved into place atomically.
"""
import argparse
import os
import subprocess
import sys
import time
import urllib.error
from concurrent.futures import ThreadPoolExecutor
from datetime import datetime, timedelta
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from salmon.utils.ecmwf_open import BASE, fetch_step, http

# Open Data names IFS geopotential height 'gh'; AIFS only provides
# geopotential 'z' (m2 s-2). AIFS-ENS has no OLR (ttr).
MODELS = {
    "ifs": {
        "path": "ifs/0p25/enfo", "suffix": "ef",
        "vars": ["u:200/850/925", "v:200/850/925", "gh:200/500/850", "tp", "ttr"],
    },
    "aifs": {
        "path": "aifs-ens/0p25/enfo", "suffix": ["cf", "pf"],
        "vars": ["u:200/850/925", "v:200/850/925", "z:200/500/850", "tp"],
    },
}


def parse_vars(specs):
    out = {}
    for s in specs:
        name, _, lev = s.partition(":")
        out[name] = set(lev.split("/")) if lev else None
    return out


def steps_for(model, max_step):
    return list(range(0, max_step + 1, 6))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("model", choices=MODELS)
    ap.add_argument("hour", choices=["00", "12"])
    ap.add_argument("date", nargs="?", default=datetime.utcnow().strftime("%Y%m%d"))
    ap.add_argument("--dest", default=os.path.expandvars("$SCRATCH/SALMON/raw_data/{m}/{m}_bucket"))
    ap.add_argument("--vars", nargs="+", help="e.g. u:200/850 tp (default per model)")
    ap.add_argument("--max-step", type=int, default=360)
    ap.add_argument("--workers", type=int, default=4)
    ap.add_argument("--max-wait", type=int, default=21600, help="seconds to wait for the run")
    ap.add_argument("--retain-days", type=int, default=40)
    a = ap.parse_args()

    cfg = MODELS[a.model]
    wanted = parse_vars(a.vars or cfg["vars"])
    dest = a.dest.format(m=a.model)
    os.makedirs(dest, exist_ok=True)
    stamp = f"{a.date}T{a.hour}00Z"
    steps = steps_for(a.model, a.max_step)

    todo = [p for p in wanted if not os.path.exists(f"{dest}/{stamp}-{p}.grib2")]
    if not todo:
        print("All files already present")
        return 0
    wanted = {p: wanted[p] for p in todo}

    suf = cfg["suffix"][0] if isinstance(cfg["suffix"], list) else cfg["suffix"]
    last = f"{BASE}/{a.date}/{a.hour}z/{cfg['path']}/{a.date}{a.hour}0000-{steps[-1]}h-enfo-{suf}.index"
    waited = 0
    while True:
        try:
            http(last, method="HEAD", retries=1)
            break
        except urllib.error.HTTPError:
            if waited >= a.max_wait:
                print(f"{stamp} not available on ECMWF Open Data")
                return 1
            print(f"{datetime.now():%F %T} waiting for {stamp}...", flush=True)
            time.sleep(300)
            waited += 300

    parts = {p: f"{dest}/{stamp}-{p}.grib2.part.{os.getpid()}" for p in wanted}
    counts = {p: 0 for p in wanted}
    handles = {p: open(parts[p], "wb") for p in wanted}
    ok = False
    try:
        with ThreadPoolExecutor(a.workers) as ex:
            for step, res in zip(steps, ex.map(
                    lambda s: fetch_step(cfg, stamp, s, wanted), steps)):
                for p in wanted:
                    for chunk in res[p]:
                        handles[p].write(chunk)
                    counts[p] += res.get(p + "#n", 0)
                print(f"{datetime.now():%T} step {step}h done", flush=True)
        ok = True
    finally:
        for h in handles.values():
            h.close()
        if not ok:
            for f in parts.values():
                os.path.exists(f) and os.remove(f)

    failed = False
    for p, tmp in parts.items():
        res = subprocess.run(["grib_count", tmp], capture_output=True, text=True)
        n = int(res.stdout.split()[-1]) if res.returncode == 0 and res.stdout.split() else -1
        if n != counts[p] or n == 0:
            print(f"ERROR: {p}: expected {counts[p]} messages, found {n}")
            os.remove(tmp)
            failed = True
            continue
        os.replace(tmp, f"{dest}/{stamp}-{p}.grib2")
        print(f"retrieved {dest}/{stamp}-{p}.grib2 ({n} messages)")

    if a.retain_days > 0:
        cutoff = time.time() - a.retain_days * 86400
        for f in os.listdir(dest):
            fp = os.path.join(dest, f)
            if f.endswith(".grib2") and os.path.getmtime(fp) < cutoff:
                os.remove(fp)
    return 1 if failed else 0


if __name__ == "__main__":
    sys.exit(main())
