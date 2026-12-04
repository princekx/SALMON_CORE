#!/bin/bash
#SBATCH --job-name=salmon_daily
#SBATCH --chdir=/home/users/prince.xavier/MJO/SALMON_v2/SALMON_CORE
#SBATCH --output=/home/users/prince.xavier/MJO/SALMON_v2/SALMON_CORE/logs/daily-%j.log
#SBATCH --cpus-per-task=8
#SBATCH --mem=80G
#SBATCH --time=06:00:00

set -euo pipefail

# Slurm executes a spool copy of this script, not the repository file.
if [[ -n "${SLURM_JOB_ID:-}" ]]; then
    PROJECT_ROOT="$PWD"
else
    PROJECT_ROOT=$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)
fi
cd "$PROJECT_ROOT"
mkdir -p logs
exec 9>logs/salmon_daily.lock
if ! flock -n 9; then
    echo "ERROR: Another SALMON daily job is running." >&2
    exit 1
fi

if [[ $# -gt 1 ]]; then
    echo "Usage: bash salmon_daily.sh [YYYY-MM-DD]" >&2
    exit 2
fi
RUN_DATE="${1:-$(date -u -d yesterday +%F)}"
if [[ ! "$RUN_DATE" =~ ^[0-9]{4}-[0-9]{2}-[0-9]{2}$ ]] ||
    [[ "$(date -u -d "$RUN_DATE" +%F)" != "$RUN_DATE" ]]; then
    echo "ERROR: Invalid run date: $RUN_DATE" >&2
    exit 2
fi

PYTHON=/data/apps/sss/environments/default-current/bin/python
export PATH="/data/apps/sss/environments/default-current/bin:/usr/bin:/bin"
export SCRATCH="${SCRATCH:-/data/scratch/prince.xavier}"
export DATADIR="${DATADIR:-/data/users/prince.xavier}"
export OMP_NUM_THREADS=1
export OPENBLAS_NUM_THREADS=1
export MKL_NUM_THREADS=1
export NUMEXPR_NUM_THREADS=1
export MPLBACKEND=Agg

echo "SALMON date=$RUN_DATE model=mogreps host=$(hostname) started=$(date -u --iso-8601=seconds)"
status=0
for recipe in mjo_mogreps eqwaves coldsurge monsoon_monitoring; do
    echo "Starting $recipe"
    if "$PYTHON" -m salmon.cli run "recipes/${recipe}.yaml" \
        --date "$RUN_DATE" --model mogreps; then
        echo "Completed $recipe"
    else
        echo "ERROR: Recipe $recipe failed; continuing independent recipes." >&2
        status=1
    fi
done

if ! "$PYTHON" - "$RUN_DATE" <<'PY'
import json
import sys
from datetime import datetime
from pathlib import Path

from salmon.utils.config import load_global_config

date = datetime.strptime(sys.argv[1], "%Y-%m-%d").strftime("%Y%m%d")
root = Path(load_global_config()["mogreps"]["plots"])
products = [
    ("mjo", "mogreps_dates.json", date, [f"MOGREPS_{date}.html"]),
    ("eqwaves", "mogreps_eqw_ens_plot_dates.json", f"{date}_00", [
        f"{date}_00/AllWaves_850_EnsProb_{date}_00Z_T{lead}h.html"
        for lead in range(-96, 169, 6)
    ]),
    ("coldsurge", "mogreps_ensmean_plot_dates.json", date, [
        f"{date}/Cold_surge_EnsMean_{date}_T{lead}h.html"
        for lead in range(24, 169, 24)
    ]),
    ("coldsurge", "mogreps_ProbMaps_plot_dates.json", date, [
        f"{date}/Cold_surge_ProbMaps_{date}_T{lead}h_Pr{threshold}.html"
        for lead in range(24, 169, 24) for threshold in (10, 20, 30)
    ]),
    ("indices", "mogreps_indices_plot_dates.json", date, [
        f"{date}/Monsoon_indices_{date}.html"
    ]),
]
for area, index_name, cycle, filenames in products:
    directory = root / area / "plot_ens"
    dates = json.loads((directory / index_name).read_text())
    if cycle not in dates:
        raise ValueError(f"{cycle} missing from {directory / index_name}")
    for filename in filenames:
        path = directory / filename
        if path.stat().st_size == 0:
            raise ValueError(f"Empty dashboard product: {path}")
    print(f"Verified {area}: {len(filenames)} plots and {index_name}")
PY
then
    echo "ERROR: Dashboard product verification failed." >&2
    status=1
fi

echo "SALMON finished=$(date -u --iso-8601=seconds) status=$status"
exit "$status"
