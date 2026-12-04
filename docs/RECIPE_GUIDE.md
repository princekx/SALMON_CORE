# SALMON Recipe and Cylc Workflow Guide

SALMON recipes describe analysis tasks in YAML. The Cylc 8 workflow runs one or
more recipe files as independent, parallel tasks.

## Run a Recipe Directly

Install SALMON in the environment used to run the workflow:

```bash
pip install -e .
```

Run one recipe from the project root:

```bash
salmon run recipes/mjo_mogreps.yaml --date 2026-10-18
```

The date is optional for Cylc runs. If omitted, the launcher uses yesterday's
UTC date. Recipe names are the YAML filenames without the `.yaml` extension.

## Cold Surge Daily Precipitation

Cold Surge precipitation is a total over complete 00:00-00:00 UTC days.
NetCDF amounts use millimetres (`lwe_thickness_of_precipitation_amount`) with
24-hour time bounds and `time: sum`. Maps and JSON use `mm/day`: for these
complete 24-hour periods the numerical value is the same as the total in mm.
No partial-day extrapolation or replacement of missing wind data with zeroes
is performed. Missing boundaries, overlaps and significant negative increments
fail processing rather than producing a misleading daily value. Negative
roundoff of at most 0.0001 mm is clipped to zero by default; IFS GRIB uses
twice the largest native `packingError`, converted to mm, to bound the error
of differencing two packed accumulations. The tolerance is recorded in the
NetCDF attributes. Missing grid cells remain masked.

MOGREPS 12Z and 18Z cycles are aligned to the same six full UTC days within
their existing seven-day horizons: from midnight after the recipe date to
midnight seven days after it. Retrieval requests six-hourly files (T+12 to
T+156 for 12Z; T+6 to T+150 for 18Z). Each day's rainfall is the difference of
the cumulative amounts at its midnight boundaries. Wind means use four
six-hourly samples in that same day, including the ending midnight.

With `previous_cycle_day: true` (set in `recipes/coldsurge.yaml`), the MOGREPS
retrieve and compute tasks also build the UTC day from 00Z on the recipe date to
the following midnight (lead `T24h`). That day is taken from the previous day's
12Z/18Z cycles (T+12 to T+36 for 12Z; T+6 to T+30 for 18Z) and prepended to the
six days above, giving `T24h` to `T168h`. Each member and day keeps its actual
cycle time in `source_forecast_reference_time`, and the NetCDF carries a
`previous_cycle_day` attribute. If any previous-day input is missing, a
warning is logged and only the six days are produced. No forecast covers the
day before the recipe date, so `T0h` is never produced.

The staged IFS `tp` stream is treated as cumulative since initialization,
not as independent six-hour amounts, even when its GRIB encoding says
`instant`. The recipe explicitly sets `precipitation_input_kind: cumulative`.
Only the verified ECMWF GRIB1 table 128, centre 98, parameter 228 restores
metres when Iris reports unknown units. Other unknown units are rejected.
For a different upstream feed, verify its convention before changing this
setting to `interval` or `rate`; those representations require time bounds.

GPM V07B/V07C daily input values already in `mm day-1` are preserved.
Their inclusive 23:59:59 endpoint is accepted as a full day and normalized to
the following midnight. Daily rate or amount conversions depend on units,
not on the `precipitation_flux` variable name.

Rebuild existing products explicitly, for example:

```bash
salmon run recipes/coldsurge.yaml --date 2026-11-08 --model mogreps --rebuild
salmon run recipes/coldsurge.yaml --date 2026-11-08 --model ifs --rebuild
salmon run recipes/coldsurge.yaml --date 2026-11-08 --model gpm --rebuild
```

The development launcher also accepts `--rebuild`. Raw inputs are not removed
or overwritten by this flag; missing MOGREPS boundary files must be retrieved.
Legacy rainfall products without verified UTC bounds are rejected by display
tasks with a rebuild message. Rebuild all three model variables together so
the rainfall, wind windows and ensemble members agree.

JSON entries provide `valid_from_utc`, `valid_to_utc`, `duration_hours`, and
`lead_hours` relative to the recipe date's 00 UTC reference, plus date-only
`valid_from` and `valid_to` fields. Clients must use these fields rather than
derive dates or leads from array indices. Missing grid cells are JSON `null`.
Probability thresholds use `>=`, matching the plotted labels. Previously
generated positional T0/T24 plots are legacy artifacts, not valid UTC products;
dashboard listings should be rebuilt from the corrected JSON periods.

## Daily Slurm Schedule on SPICE

`salmon_daily.sh` runs `mjo_mogreps`, `eqwaves`, `coldsurge`, and
`monsoon_monitoring` sequentially with `--model mogreps`. With no argument it
processes yesterday's UTC date. It uses the shared `default-current` Python
environment, eight CPUs, 80 GB RAM, and a six-hour limit. Site-specific paths
in the Slurm directives must be adjusted when deploying elsewhere.

Submit a manual run or backfill from the repository root:

```bash
mkdir -p logs
sbatch salmon_daily.sh
sbatch salmon_daily.sh 2026-12-01
```

Logs are written to `logs/daily-<jobid>.log`. An advisory lock rejects
overlapping daily jobs. Independent recipes continue after a failure, but the
batch job exits non-zero if any recipe fails or any required dashboard plot
or date-index entry is missing. MJO plots are generated from all 18 archived
RMM members. MOGREPS plots and date indexes are written directly to
`$DATADIR/SALMON/processed_SEA_data/mogreps`, matching the dashboard links.
Raw and intermediate data remain on scratch.
The monsoon recipe uses members 000-017, matching the MJO member set rather
than merging incomplete files left over from the later cycle's members.

Use `scrontab -e` (Slurm's scheduler, not Unix `crontab`) and add:

```cron
0 8 * * * /usr/bin/sbatch /home/users/prince.xavier/MJO/SALMON_v2/SALMON_CORE/salmon_daily.sh
```

This submits daily at 08:00 in the Slurm controller's timezone; it does not
guarantee an immediate job start. Replace overlapping legacy MJO, Cold Surge,
EqWaves, and monsoon-indices schedules rather than running both versions.
Keep the existing JASMIN transfer entry, which publishes persistent products
every six hours. Dashboard updates on JASMIN follow the next successful
transfer after computation. Monitor with `squeue -u "$USER"` and inspect
completed-job status with `sacct`.

## Run with Cylc 8

Validate the default workflow and an example recipe selection:

```bash
cylc validate ./cylc
cylc validate --set-list recipes=eqwaves,coldsurge ./cylc
```

Install the workflow once, from the project root:

```bash
cylc install ./cylc --workflow-name=SALMON
```

By default, all four configured recipes run in parallel: `mjo_mogreps`,
`eqwaves`, `coldsurge`, and `monsoon_monitoring`. Start that default run with:

```bash
cylc play SALMON
```

Select one or more recipes when starting a run with `--set-list`:

```bash
cylc play --set-list recipes=eqwaves,coldsurge SALMON
cylc play --set-list recipes=mjo_mogreps SALMON
```

Use `run_date` to override the default date. All selected tasks receive the
same value:

```bash
cylc play --set-list recipes=eqwaves,coldsurge \
	--set 'run_date="2026-10-18"' SALMON
```

The default platform is Cylc's `localhost` platform. To use a configured site
platform, set `platform` when starting the workflow, for example:

```bash
cylc play --set 'platform="spice"' SALMON
```

The platform must be configured in the Cylc site or user configuration. The
examples in `cylc/site/` are platform configuration fragments, not workflow
source files.

Monitor a run with `cylc tui SALMON` or `cylc gscan`. Per-task job logs are
stored under the workflow's Cylc run directory. A failed SALMON command exits
the task with a non-zero status, which Cylc records as a failed task.

## Add a Recipe to the Default Run

Add the recipe YAML under `recipes/`, then add its filename stem to the default
`selected_recipes` list near the top of `cylc/flow.cylc`. A recipe can also be
run without changing the default list by passing its filename stem through
`--set-list recipes=...`.

Before launching a production run, validate the workflow and ensure the
selected recipe files and their required input data are available. The full
workflow executes real SALMON analysis and may access substantial scientific
data; use a subset when only checking a specific recipe.
