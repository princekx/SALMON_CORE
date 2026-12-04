#!/bin/bash
set -euxo pipefail
if [[ $# -lt 1 || $# -gt 2 || -z "$1" ]]; then
	echo "Usage: $0 RECIPE [YYYY-MM-DD]" >&2
	exit 2
fi

RECIPE="$1"
DATE="${2:-}"
if [[ -z "$DATE" ]]; then
	DATE=$(date -u -d "yesterday" +%Y-%m-%d)
fi

WORKFLOW_RUN_DIR="${CYLC_WORKFLOW_RUN_DIR:?CYLC_WORKFLOW_RUN_DIR must be set by Cylc}"
SOURCE_CYLC_DIR=""
for source_candidate in \
	"${WORKFLOW_RUN_DIR}/../_cylc-install/source" \
	"${WORKFLOW_RUN_DIR}/_cylc-install/source"; do
	if [[ -d "$source_candidate" ]]; then
		SOURCE_CYLC_DIR=$(readlink -f -- "$source_candidate")
		break
	fi
done

if [[ -z "$SOURCE_CYLC_DIR" ]]; then
	echo "Cannot locate Cylc workflow source from ${WORKFLOW_RUN_DIR}" >&2
	exit 1
fi

PROJECT_ROOT=$(cd "${SOURCE_CYLC_DIR}/.." && pwd)
RECIPE_PATH="${PROJECT_ROOT}/recipes/${RECIPE}.yaml"

if [[ ! -f "${RECIPE_PATH}" ]]; then
	echo "Recipe not found: ${RECIPE_PATH}" >&2
	exit 1
fi

# Run the recipe using an absolute recipe path.
salmon run "${RECIPE_PATH}" --date "$DATE"
