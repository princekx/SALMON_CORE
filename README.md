# SALMON_CORE - Southeast Asia Large Scale Monitoring tool

SALMON_CORE is a suite of tools for sub-seasonal to seasonal (S3) climate analysis in Southeast Asia.

## Key Features
- **Modular Architecture**: Re-engineered into a `salmon` package with clear separation of core logic, utilities, and scientific modules.
- **Recipe-Driven Workflows**: Workflows are defined in YAML recipes, making it easy to create new experiments without changing code.
- **CLI Interface**: A unified command-line interface for running recipes.
- **Automated Path Resolution**: Supports environment variables and automatically generates output directories based on the model and recipe name.

## Installation
```bash
pip install -e .
```

## Usage
### Running a Recipe
```bash
salmon run recipes/mjo_mogreps.yaml --date 2026-02-12
```

### Running a Recipe for a Single Model
```bash
salmon run recipes/coldsurge.yaml --date 2026-02-12 --model gpm
```

### Development Runner

`dev_run.sh` is a convenience wrapper for running recipes during development. With no recipe specified, it runs every `recipes/*.yaml` file sequentially. Its current defaults are the date `2026-08-16`, model `mogreps`, and debug logging.

```bash
# Run every recipe with the defaults
./dev_run.sh

# Run one recipe (use the filename without .yaml)
./dev_run.sh --recipe coldsurge

# Override the date and model
./dev_run.sh --recipe mjo_mogreps --date 2026-06-01 --model glosea

# Disable debug logging
./dev_run.sh --recipe coldsurge --no-debug
```

Use `--recipe all` to explicitly run all recipes. The date, model, and debug options apply to each recipe in an all-recipes run. Update the default date in `dev_run.sh` or pass `--date` when running a different forecast initialization date.

## Retrieving IFS / AIFS ensemble data

`scripts/retrieve_ecmwf_ens.sh` fetches the ECMWF ensemble GRIB files into the `raw` directories configured in `salmon_config.yaml`, so SALMON no longer relies on the external ppdev scripts. It waits for the files to appear, keeps only the fields SALMON uses, validates each file, and then moves it into place.

```bash
sbatch scripts/retrieve_ecmwf_ens.sh ifs 00 20261206    # or: aifs, and 12 for the 12Z cycle
```

| Variable | Levels kept | Used by |
|----------|-------------|---------|
| `u`, `v` | 200, 850, 925 hPa | MJO, eqwaves, cold surge, monsoon indices |
| `z` | 200, 500, 850 hPa | eqwaves (geopotential height) |
| `tp` | surface | cold surge, eqwaves |
| `ttr` (OLR) | surface | MJO (IFS only; AIFS-ENS has no OLR) |

Override the defaults with environment variables: `SRC_HOST` (empty for a local copy), `SRC_DIR`, `DEST_DIR`, `VARS` (space-separated `name:level/level` or `name:all`), `MAX_WAIT`, `RETAIN_DAYS`. The source host needs passwordless ssh for the running user.

### Downloading directly from ECMWF Open Data

Set `SOURCE=ecmwf-open` (or run `scripts/retrieve_ecmwf_open.py <ifs|aifs> <HH> [YYYYMMDD]` directly) to download from `data.ecmwf.int` instead, with no credentials or Met Office hosts needed. It fetches only the required fields (byte ranges) for steps 0-360 h every 6 h and writes `<YYYYMMDD>T<HH>00Z-<param>.grib2` to the same `$SCRATCH/.../<model>_bucket` directory. Differences from the Met Office feed:

- Files are GRIB2, and IFS geopotential is `gh` (height, gpm). AIFS provides `z` (m2 s-2) and no OLR.
- IFS Open Data has 50 perturbed members and no control; AIFS has the control plus 50 members.
- `tp` is in metres for IFS but kg m-2 (mm) for AIFS. `ttr` is accumulated J m-2 (OLR = -ttr / seconds since T+0).
- Only the most recent few days are on the ECMWF server.

### IFS analysis histories for MJO and equatorial waves

The `mjo_ifs` and `eqwaves_ifs` recipes begin with their own
`RetrieveIFSAnalysisData` task. They no longer reuse the Met Office analysis
history. History lengths match the MOGREPS workflows:

- **MJO:** 201 calendar days, including the requested date. Winds at 200/850 hPa
  are the mean of the 00/12 UTC T+0 fields. Daily positive-upward OLR is the
  mean of the two cycles' T+0--12 h accumulated `ttr`, divided by 43,200 seconds
  and sign-reversed. As with the MOGREPS daily history, completing the last day
  requires data after its 00 UTC initialization.
- **EqWaves:** 332 six-hourly samples, from initialization minus 82 days 18 hours
  through initialization. Winds and geopotential height at 200/850 hPa use T+0
  from each 00/06/12/18 UTC cycle. Precipitation uses the preceding cycle's
  T+0--6 h accumulation, converted to kg m-2, so the window ends at the sample
  time. Geopotential (`z`) is converted to height when necessary.

T+0 accumulated OLR/precipitation cannot supply non-zero fluxes, hence the short
forecast intervals above. These are analysis-like forecast histories, not ERA5.
Only deterministic/control fields are accepted; perturbed ensemble members are
not substituted. Tasks search local `ifs.bucket` and `ifs.raw` variable files
(`YYYYMMDDTHH00Z-{u,v,gh,z,tp,ttr}.grib2`, `.grib`, or `.grb2`, either directly
or in a `YYYYMMDD` subdirectory). Missing fields are downloaded from the
0.25-degree IFS Open Data **OPER/FC** stream, not the perturbed ensemble.
If the primary ECMWF endpoint returns HTTP 404, analysis retrieval tries the
[public AWS replica](https://registry.opendata.aws/ecmwf-forecasts/), which can
retain historical cycles beyond the primary endpoint's approximately four-day
window. Indexes and GRIB byte ranges are read from the same source, and the same
date/cycle, unperturbed-member, forecast-step, grid and unit validation applies.
Local precipitation/OLR messages with incompatible accumulation intervals are
logged and skipped so another local message or an Open Data download can supply
the required interval. Downloaded fields must still pass interval validation.

Selected downloads are retained in `ifs.analysis_raw`; incremental daily/
six-hourly NetCDF caches and combined histories live in `ifs.analysis_processed`.
New samples are reloaded from NetCDF before concatenation so their metadata
matches reused samples when a backfill resumes.
These separate caches are not pruned by the ensemble download script's 40-day
retention. Use `download: False` in a retrieval task's configuration for
local-only operation. No Met Office fallback or shortened history is used:
missing dates fail explicitly. If a date is absent from both the primary
endpoint and AWS replica, initial backfilling requires local historical
deterministic/control GRIB files covering the missing history, including OLR
for MJO and all four cycles for EqWaves. Other HTTP/transport errors are surfaced
rather than treated as evidence that a historical field does not exist.
An exhausted HTTP 503 also permits replica failover; the official AWS CloudFront
CDN is tried after the S3 origin. If every source fails and any returned 503,
retrieval reports service unavailability rather than falsely reporting missing
historical data. Authentication/authorization and other errors are not hidden.
The history recipes use one retrieval worker each to limit AWS request rates;
HTTP 503 retries back off for 30, 60 and 120 seconds before source failover.
IFS concatenated/anomaly caches from the previous Met Office-history workflow
are recomputed rather than silently reused.

Both IFS recipes run retrieval before index computation and plotting. To run
only retrieval, using the same task configuration and full history lengths:

```bash
python scripts/retrieve_ifs_analysis.py mjo --date 2026-12-07
python scripts/retrieve_ifs_analysis.py eqwaves --date 2026-12-07
```

For a Cylc run restricted to these IFS workflows, set
`recipes=['mjo_ifs', 'eqwaves_ifs']`. The usual default run date is yesterday;
choose a completed day for MJO because its last daily OLR value needs both
00/12 UTC cycles' first 12 forecast hours.

### MJOcast-method RMM computation

Both `mjo_mogreps` and `mjo_ifs` now use the MJOcast scientific method:
ERA5 day-of-year climatology, a current-day-inclusive trailing 120-day mean,
and projection onto the normalized multivariate ERA5 EOFs. This is a compact
implementation using the same `eofs` solver, not the upstream plotting or
verification routines. The reference reproduces the isolated MJOcast comparisons;
it is not interchangeable with SALMON's former fixed-EOF RMM definition.

Prepare the reference once after installing the dependencies (`pip install -e .`):

```bash
python scripts/prepare_mjocast_reference.py
```

This downloads checksum-verified ERA5 climatology and 1960–2022 filtered training
anomalies from [MJOcast](https://github.com/WillyChap/MJOcast), pinned to commit
`326fd9f2019c8f364bedf81cc73d7c97b6b461b3`, fits/orients the reference EOFs, and
saves a compact `mjocast_reference.nc` under `mjo.reference_dir` (default
`$DATADIR/SALMON/mjo_reference/mjocast`). Temporary training downloads are removed.
For an existing copy, supply `--source-dir /path/to/MJOcast/Observations`.
Production runs reuse this reference; they do not refit EOFs or download data
implicitly. Missing/invalid reference data fail explicitly.

The analysis retrieval requirements are unchanged: 201 daily samples, retaining
40 analysis days plus seven forecast days in the output. MOGREPS uses GL-MN;
IFS requires its own IFS history with **no GL-MN fallback**. Consecutive daily
coverage is checked; the first plotted day needs 120 preceding analysis days.

New member tables go to
`<model.archive>/mjo/mjocast/rmms/YYYYMMDD/createdPCs.15sn.YYYYMMDD.fcast.MMM.txt`,
with reference/source provenance in adjacent JSON files. Existing native tables
under `<model.archive>/mjo/rmms/` and native intermediate caches are left untouched.
The CSV columns, filenames, plot appearance and plot output locations are
unchanged; plots now read the MJOcast archive branch without falling back to
native indices.

The former native computation is retained as
`salmon.modules.mjo.native.NativeMJOIndices` for reproducibility. To explicitly
run that archived task, select its module/class in a separate recipe and set
`mjo_method: native` in that recipe's defaults so the existing plotting task
reads the native branch. Normal recipes select `mjo_method: mjocast`.

## Standalone dashboard (no server)

`salmon/dashboard/` is a self-contained, offline version of the cold-surge map viewer (local Leaflet/d3/flatpickr and a bundled country-borders basemap). Build it from the processed JSON products and open `index.html` straight from disk:

```bash
python scripts/build_dashboard.py --out $DATADIR/SALMON/dashboard --days 14
```

The data are written as `<script>`-loadable `data/<model>/<layer>/<date>.js` files listed in `manifest.js`, since browsers block `fetch()` on `file://`. The default model list includes GPM's daily mean map as well as its observation plot. Re-run the command after new cold-surge products are produced; the output folder can be zipped and moved anywhere.

Map fields and wind vectors are resampled to 0.5° for display only; source products retain their original resolution. Wind vectors appear as a separate optional overlay when enabled in the ensemble-mean layer, and their data files are loaded only when requested.

The bottom-left icon toolbar groups zoom and reset-view buttons with independent pan (hand), point-selection (pointer), and hover-tooltip (speech bubble) toggles. Blue/pressed buttons are enabled; these choices persist when switching models, dates, or lead times. The sliders icon collapses or expands the toolbar. Map and point-plot save buttons use picture (PNG) and document (PDF) icons; hover over a button for its label. All icon buttons have accessible names. Point-plot exports include model, start date, and coordinates. Everything works directly from the standalone HTML without a server.

## Running with Cylc 8

This project includes a ready-to-run Cylc 8 workflow to automate the execution of SALMON recipes.

### 1. Choose Your Platform

The workflow can be run on two platforms:
- `local`: Runs tasks as background jobs on your local machine.
- `spice`: Submits tasks to the SLURM scheduler on the SPICE platform.

### 2. One-Time Setup for SPICE

If you are running on `spice`, you need to perform this one-time setup to tell Cylc where to find the platform configuration:
```bash
cylc config --set 'global.cylc[symlink dirs] = /home/users/prince.xavier/MJO/SALMON_v2/SALMON_CORE/cylc/site'
```

### 3. Install the Workflow

Navigate to the `cylc` directory and install the workflow. This step registers the workflow with Cylc and only needs to be done once, or whenever `flow.cylc` changes.

```bash
cd cylc
cylc install --symlink
```

### 4. Run the Workflow

To start the workflow, use the `cylc play` command with your chosen platform:
```bash
cylc play SALMON --set="platform=<YOUR_PLATFORM>"
```
Replace `<YOUR_PLATFORM>` with either `local` or `spice`.

This will start the scheduler in the foreground. You can monitor all your running workflows with the command:
```bash
cylc gscan
```

### Local Run Example

Here is a complete example of how to install and run the workflow on your local machine:

1.  **Navigate to the workflow directory:**
    ```bash
    cd $USER/MJO/SALMON_v2/SALMON_CORE/cylc
    ```

2.  **Install the workflow:**
    ```bash
    cylc install --workflow-name=SALMON
    ```

3.  **Run the workflow:**
    ```bash
    cylc play SALMON --set="platform='local'"
    ```

## Documentation
- **Development Guide**: [How to add new recipes and tasks](docs/RECIPE_GUIDE.md)
- **API Documentation**: Detailed API documentation can be generated using Sphinx:
```bash
cd docs
make html
```
