#!/bin/bash
#SBATCH --job-name=dev_run
#SBATCH --output=logs/dev_run.out
#SBATCH --error=logs/dev_run.err
#SBATCH --time=1:00:00
#SBATCH --mem=80gb
#SBATCH --cpus-per-task=8
# ============================================================
# SALMON dev_run.sh  —  Run salmon run during development
#
# Usage:
#   ./dev_run.sh                        # uses today's date, mjo_mogreps recipe
#   ./dev_run.sh --recipe coldsurge     # use recipes/coldsurge.yaml
#   ./dev_run.sh --date 2024-01-15      # use a specific date
#   ./dev_run.sh --model glosea         # pass a model to salmon run
#   ./dev_run.sh --no-debug             # suppress debug logging
#   ./dev_run.sh --recipe mjo_mogreps --date 2024-06-01 --model glosea
#
# Because salmon is installed in editable mode (pip install -e .),
# every code change you make is picked up immediately on the next run.
# ============================================================

set -euo pipefail

SCRIPT_DIR="/home/users/prince.xavier/MJO/SALMON_v2/SALMON_CORE"
RECIPES_DIR="$SCRIPT_DIR/recipes"

# if no recipe is specified, run all recipes
# ── Defaults ────────────────────────────────────────────────
RECIPE=""
#DATE="$(date +%Y-%m-%d)"
DATE="2026-08-16"
DEBUG="--debug"
MODEL="mogreps"
EXTRA_ARGS=()

# ── Parse arguments ─────────────────────────────────────────
while [[ $# -gt 0 ]]; do
    case "$1" in
        --recipe)  RECIPE="$2";     shift 2 ;;
        --date)    DATE="$2";       shift 2 ;;
        --model)   MODEL="$2";      shift 2 ;;
        --no-debug) DEBUG="";       shift   ;;
        --rebuild) EXTRA_ARGS+=(--rebuild); shift ;;
        *) echo "Unknown option: $1"; exit 1 ;;
    esac
done

if [[ -z "$RECIPE" || "$RECIPE" == "all" ]]; then
    shopt -s nullglob
    RECIPE_FILES=("$RECIPES_DIR"/*.yaml)
    shopt -u nullglob

    if [[ ${#RECIPE_FILES[@]} -eq 0 ]]; then
        echo "ERROR: No recipe files found in $RECIPES_DIR"
        exit 1
    fi

    for RECIPE_FILE in "${RECIPE_FILES[@]}"; do
        echo "======================================================"
        echo "  SALMON Development Run"
        echo "  Recipe : $RECIPE_FILE"
        echo "  Date   : $DATE"
        echo "  Model  : ${MODEL:-(default)}"
        echo "  Debug  : ${DEBUG:-(off)}"
        echo "======================================================"
        echo ""

        if [[ -n "$MODEL" ]]; then
            salmon run "$RECIPE_FILE" --date "$DATE" --model "$MODEL" $DEBUG "${EXTRA_ARGS[@]}"
        else
            salmon run "$RECIPE_FILE" --date "$DATE" $DEBUG "${EXTRA_ARGS[@]}"
        fi
    done
    exit 0
fi

RECIPE_FILE="$RECIPES_DIR/${RECIPE}.yaml"

# ── Validate ────────────────────────────────────────────────
if [[ ! -f "$RECIPE_FILE" ]]; then
    echo "ERROR: Recipe not found: $RECIPE_FILE"
    echo "Available recipes:"
    ls "$RECIPES_DIR"/*.yaml | xargs -n1 basename
    exit 1
fi

# ── Run ────────────────────────────────────────────────
echo "======================================================"
echo "  SALMON Development Run"
echo "  Recipe : $RECIPE_FILE"
echo "  Date   : $DATE"
echo "  Model  : ${MODEL:-(default)}"
echo "  Debug  : ${DEBUG:-(off)}"
echo "======================================================"
echo ""

if [[ -n "$MODEL" ]]; then
    salmon run "$RECIPE_FILE" --date "$DATE" --model "$MODEL" $DEBUG "${EXTRA_ARGS[@]}"
else
    salmon run "$RECIPE_FILE" --date "$DATE" $DEBUG "${EXTRA_ARGS[@]}"
fi
