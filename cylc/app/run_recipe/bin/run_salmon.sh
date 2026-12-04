#!/bin/bash
set -euxo pipefail
TASK_NAME="${CYLC_TASK_NAME:-}"
RECIPE="${1:-${TASK_NAME#run_recipe_}}"
SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"

if [[ -z "$RECIPE" || "$RECIPE" == "$TASK_NAME" ]]; then
	echo "Recipe name is required (pass it as an argument or set CYLC_TASK_NAME)." >&2
	exit 2
fi

exec bash "${SCRIPT_DIR}/run_recipe.sh" "$RECIPE" "${2:-}"
