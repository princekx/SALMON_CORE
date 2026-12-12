#!/bin/bash
# Submit IFS MJO, equatorial waves, and cold-surge recipe jobs for a given model initialization date.
# Log file names use this date, not the current date.
# Usage: bash scripts/submit_ifs_recipes.sh 2026-12-11

set -euo pipefail

if [[ $# -ne 1 ]] || [[ ! "$1" =~ ^[0-9]{4}-[0-9]{2}-[0-9]{2}$ ]]; then
    echo "Usage: $0 YYYY-MM-DD (model init date, e.g. yesterday or a completed day)" >&2
    exit 2
fi

model_date=$1  # e.g. 2026-12-11 (the model initialization date)
date_compact=${model_date//-/}  # Convert 2026-12-11 to 20261211
PROJECT_ROOT=$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)
cd "$PROJECT_ROOT"
mkdir -p logs

RUN_SCRIPT=$(mktemp)
trap "rm -f '$RUN_SCRIPT'" EXIT

cat > "$RUN_SCRIPT" <<'RUNNER_EOF'
#!/bin/bash
set -euo pipefail
cd /home/users/prince.xavier/MJO/SALMON_v2/SALMON_CORE
export PATH="/data/apps/sss/environments/default-current/bin:/usr/bin:/bin"
export SCRATCH="/data/scratch/prince.xavier"
export DATADIR="/data/users/prince.xavier"
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 NUMEXPR_NUM_THREADS=1
export MPLBACKEND=Agg PYTHONUNBUFFERED=1
PYTHON=/data/apps/sss/environments/default-current/bin/python
recipe=$1
model_date=$2
echo "IFS recipe=$recipe model_date=$model_date job=$SLURM_JOB_ID host=$(hostname) started=$(date -u --iso-8601=seconds)"
status=0
if "$PYTHON" -m salmon.cli run "recipes/$recipe.yaml" --date "$model_date" --model ifs; then
    echo "RECIPE COMPLETE: $recipe"
else
    status=$?
    echo "ERROR: $recipe failed with exit status $status" >&2
fi
case "$recipe" in
    mjo_ifs|eqwaves_ifs)
        if "$PYTHON" "scripts/check_ifs_analysis.py" "${recipe%_ifs}" --date "$model_date"; then
            echo "ANALYSIS VERIFIED: $recipe"
        else
            status=1
            echo "ERROR: $recipe analysis history is incomplete or invalid" >&2
        fi
        ;;
esac
echo "IFS finished=$(date -u --iso-8601=seconds) status=$status"
exit "$status"
RUNNER_EOF

chmod +x "$RUN_SCRIPT"

# Check for ECMWF Open Data availability
echo "Checking ECMWF Open Data availability for $date_compact 00Z..." >&2
export PYTHONUNBUFFERED=1
/data/apps/sss/environments/default-current/bin/python - <<PY 2>&1 | head -20
import sys, urllib.error
sys.path.insert(0, "$PROJECT_ROOT")
from salmon.utils.ecmwf_open import BASE, http
last = f"{BASE}/$date_compact/00z/ifs/0p25/enfo/{date_compact}000000-360h-enfo-ef.index"
try:
    http(last, method="HEAD", retries=1)
    print("Available on ECMWF Open Data")
except urllib.error.HTTPError as exc:
    print(f"HTTP {exc.code}; will wait up to 6 hours")
    sys.exit(1 if exc.code not in (404, 503) else 0)
PY

echo "Submitting forecast download (logs/ifs_forecast_${model_date}-JOBID.log)..." >&2
forecast_job=$(sbatch --parsable --partition=cpu --job-name="ifs_forecast_${model_date}" \
    --chdir="$PROJECT_ROOT" --cpus-per-task=2 --mem=16G --time=06:00:00 \
    --output="logs/ifs_forecast_${model_date}-%j.log" \
    --wrap='export PATH=/data/apps/sss/environments/default-current/bin:/usr/bin:/bin SCRATCH=/data/scratch/prince.xavier DATADIR=/data/users/prince.xavier PYTHONUNBUFFERED=1; \
/data/apps/sss/environments/default-current/bin/python scripts/retrieve_ecmwf_open.py ifs 00 '$date_compact' --max-step 192 --vars u:200/850 v:200/850 gh:200/850 tp ttr --workers 2')
echo "  Forecast download: job $forecast_job"

echo "Submitting analysis history recipes (logs/{mjo_ifs,eqwaves_ifs}_${model_date}-JOBID.log)..." >&2
for recipe in mjo_ifs eqwaves_ifs; do
    job=$(sbatch --parsable --partition=cpu-long --job-name="${recipe}_${model_date}" \
        --dependency=afterany:"$forecast_job" \
        --chdir="$PROJECT_ROOT" --cpus-per-task=8 --mem=80G --time=12:00:00 \
        --output="logs/${recipe}_${model_date}-%j.log" \
        "$RUN_SCRIPT" "$recipe" "$model_date")
    echo "  $recipe: job $job"
done

echo "Submitting cold-surge recipe (logs/ifs_coldsurge_${model_date}-JOBID.log)..." >&2
job=$(sbatch --parsable --partition=cpu --job-name="ifs_coldsurge_${model_date}" \
    --chdir="$PROJECT_ROOT" --cpus-per-task=8 --mem=80G --time=06:00:00 \
    --output="logs/ifs_coldsurge_${model_date}-%j.log" \
    "$RUN_SCRIPT" coldsurge "$model_date")
echo "  Cold surge: job $job"

echo "" >&2
echo "Active queue:" >&2
squeue --me -o '%.18i %.10P %.40j %.10T %.10l %.20R'
