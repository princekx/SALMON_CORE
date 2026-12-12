#!/bin/bash -l
#SBATCH --mem=2G
#SBATCH --time=06:00:00
#
# Retrieve the ECMWF ensemble forecast fields SALMON needs, replacing the
# external ppdev scripts (get_ecmwf-ens_data_from_previn.sh and
# get_ecmwf-aifs-ens_data_from_previn.sh).
#
# Usage:  retrieve_ecmwf_ens.sh <ifs|aifs> <HH: 00|12> [YYYYMMDD]
#
# Only the variables and pressure levels SALMON uses are kept. Each file is
# fetched to a temporary name, subset to the required levels (which also
# validates the GRIB, so truncated transfers are retried) and then moved into
# place atomically, so SALMON never sees a partial file.
#
# Everything below can be overridden from the environment.

set -u

MODEL=${1:?usage: $0 <ifs|aifs> <HH> [YYYYMMDD]}
HH=${2:?usage: $0 <ifs|aifs> <HH> [YYYYMMDD]}
YYYYMMDD=${3:-$(date +%Y%m%d)}

# SOURCE=ecmwf-open downloads from ECMWF Open Data instead (no credentials).
if [ "${SOURCE:-}" == "ecmwf-open" ]; then
    exec python3 "$(dirname "$(readlink -f "$0")")/retrieve_ecmwf_open.py" "$MODEL" "$HH" "$YYYYMMDD"
fi

# Variable -> pressure levels to keep ("all" = no level subsetting, i.e.
# surface/single-level fields). Winds: 200/850 for MJO, eqwaves and cold
# surge, 925 for the monsoon indices. Geopotential: 500 plus 200/850 for
# the eqwaves geopotential-height waves.
case "$MODEL" in
    ifs)
        SRC_HOST=${SRC_HOST-enext@exvenexttst01}   # empty = local copy
        SRC_DIR=${SRC_DIR:-/data/en/enext/split/ecmwf-medium-range-ens}
        DEST_DIR=${DEST_DIR:-$SCRATCH/SALMON/raw_data/ifs/ifs_bucket}
        VARS=${VARS:-"u:200/850/925 v:200/850/925 z:200/500/850 tp:all ttr:all"}
        ;;
    aifs)
        SRC_HOST=${SRC_HOST-enext@exvenextdev01}
        SRC_DIR=${SRC_DIR:-/data/en/enext/split/ecmwf-medium-range-ens}
        DEST_DIR=${DEST_DIR:-$SCRATCH/SALMON/raw_data/aifs/aifs_bucket}
        # AIFS-ENS does not provide OLR (ttr).
        VARS=${VARS:-"u:200/850/925 v:200/850/925 z:200/500/850 tp:all"}
        ;;
    *) echo "Unknown model '$MODEL' (use ifs or aifs)"; exit 2 ;;
esac

MAX_WAIT=${MAX_WAIT:-21600}     # seconds to wait for the model data to arrive
POLL=${POLL:-60}
RETAIN_DAYS=${RETAIN_DAYS:-40}  # delete older files from DEST_DIR (0 = keep all)

if [ "$HH" == "18" ]; then
    run_date=$(date -d "${YYYYMMDD} - 1 days" +%Y%m%d)
else
    run_date=$YYYYMMDD
fi
stamp="${run_date}T${HH}00Z"

mkdir -p "$DEST_DIR" || exit 1
echo "model=$MODEL cycle=$stamp src=${SRC_HOST:-local}:$SRC_DIR dest=$DEST_DIR"

remote() {  # run a command on the source host, or locally if none is set
    if [ -n "$SRC_HOST" ]; then ssh -o BatchMode=yes ${SSH_OPTS:-} "$SRC_HOST" "$@"; else bash -c "$*"; fi
}

fetch() {  # fetch <remote path> <local path>
    if [ -n "$SRC_HOST" ]; then scp -q -o BatchMode=yes ${SSH_OPTS:-} "$SRC_HOST:$1" "$2"; else cp "$1" "$2"; fi
}

all_present() {
    local item name
    for item in $VARS; do
        name=${item%%:*}
        remote "test -s ${SRC_DIR}/${stamp}-${name}.grib" || return 1
    done
}

waited=0
until all_present; do
    if [ "$waited" -ge "$MAX_WAIT" ]; then
        echo "Waited ${MAX_WAIT}s without all files appearing. Giving up."
        exit 1
    fi
    echo "$(date '+%F %T') waiting for $stamp data..."
    sleep "$POLL"
    waited=$((waited + POLL))
done
echo "$(date '+%F %T') all files present, retrieving"

failed=0
for item in $VARS; do
    name=${item%%:*}
    levels=${item#*:}
    out="${DEST_DIR}/${stamp}-${name}.grib"
    if [ -s "$out" ]; then
        echo "$out already exists, skipping"
        continue
    fi
    ok=no
    for attempt in 1 2 3; do
        tmp="${out}.part.$$"
        raw="${out}.raw.$$"
        if fetch "${SRC_DIR}/${stamp}-${name}.grib" "$raw"; then
            if [ "$levels" == "all" ]; then
                grib_copy "$raw" "$tmp"
            else
                grib_copy -w "level=${levels}" "$raw" "$tmp"
            fi
            if [ $? -eq 0 ] && [ -s "$tmp" ]; then
                mv "$tmp" "$out" && ok=yes
            fi
        fi
        rm -f "$raw" "$tmp"
        [ "$ok" = yes ] && break
        echo "$name: attempt $attempt failed, retrying"
        sleep 30
    done
    if [ "$ok" = yes ]; then
        echo "$(date '+%F %T') retrieved $out"
    else
        echo "ERROR: could not retrieve $name for $stamp"
        failed=1
    fi
done

if [ "$RETAIN_DAYS" -gt 0 ]; then
    find "$DEST_DIR" -maxdepth 1 -name '*.grib' -mtime +"$RETAIN_DAYS" -delete
fi

[ "$failed" -eq 0 ] && echo "Finished $stamp" || exit 1
