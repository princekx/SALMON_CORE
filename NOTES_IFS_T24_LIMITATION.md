# IFS Cold Surge T+24 Lead Time Limitation

## Problem

As of 2026-12-14, IFS cold-surge forecasts are generated starting at **T+48 lead time**,  missing **T+24** (which MOGREPS provides).

Example output for 2026-12-11:
- IFS: T+[48, 72, 96, 120, 144, 168] hours
- MOGREPS: T+[24, 48, 72, 96, 120, 144, 168] hours

## Root Cause

IFS ENS uses **12Z initialization** (`20261211T1200Z-*.grib`). With 6-hourly forecast steps:
- T+0 = 2026-12-11 12:00 UTC
- T+6 = 2026-12-11 18:00 UTC
- T+12 = 2026-12-12 00:00 UTC (first UTC midnight boundary)
- T+36 = 2026-12-13 00:00 UTC (second UTC midnight boundary)

The first complete UTC day (2026-12-11 00:00 to 2026-12-12 00:00) **cannot be derived from a single 12Z init run**:
- 2026-12-11 00:00 is BEFORE the init time (12:00)
- Would need data from the PREVIOUS day's run (2026-12-10 12Z)
- Specifically: 2026-12-10 12Z at T+36 to T+60 covers 2026-12-12 00:00 (wait, this is confusing)

Actually, let me recalculate:
- 2026-12-10 12Z init: T+36 = 2026-12-12 00:00, T+60 = 2026-12-14 00:00
- These are too late; don't help with 2026-12-11 coverage.

The real issue: **To cover the UTC day 2026-12-11 00:00 to 2026-12-12 00:00**, we would need a forecast initialized BEFORE 2026-12-11 00:00. The best option is:
- 2026-12-10 12Z init: T+12 = 2026-12-11 00:00, T+36 = 2026-12-12 00:00
- This covers exactly the UTC day 2026-12-11!

**MOGREPS Workaround:** MOGREPS uses both 12Z and 18Z cycles:
- 2026-12-11 12Z: T+36 to T+60 covers 2026-12-13 00:00 to 2026-12-14 00:00
- 2026-12-11 18Z: T+6 to T+30 covers 2026-12-12 00:00 to 2026-12-13 00:00
- Together they provide continuous coverage including T+24

## Solution: Implement `previous_cycle_day` for IFS

Similar to [salmon/modules/coldsurge/mogreps_tasks.py:_previous_cycle_day()](file:///home/users/prince.xavier/MJO/SALMON_v2/SALMON_CORE/salmon/modules/coldsurge/mogreps_tasks.py:421), we need to:

1. **Retrieve previous day's IFS data** (2026-12-10 12Z when processing 2026-12-11)
   - IFS files are stored as `YYYYMMDDT1200Z-*.grib` in `/data/scratch/ppdev/ecmwf-ens-realtime/`
   - Previous day would be in the same directory with date `20261210T1200Z-*.grib`

2. **Load and aggregate previous day's forecast**
   - Use forecast steps that cover the first complete UTC day
   - For 2026-12-10 12Z: steps T+12 to T+36 (6-hour boundary to boundary)
   - This covers 2026-12-11 00:00 to 2026-12-12 00:00

3. **Merge with current day's data**
   - Current day (2026-12-11 12Z): T+48+ provides days 2, 3, etc.
   - Previous day overlap: T+12-T+36 provides day 1
   - Concatenate along time dimension
   - Label first window as T+24 (since it ends at recipe_midnight + 24h)

4. **Add config option** to `recipes/coldsurge.yaml`:
   ```yaml
   config:
     precipitation_input_kind: cumulative
     previous_cycle_day: true  # Enable T+24 from previous run
   ```

## Implementation Notes

- **Boundary calculation**: Previous day's T+12-T+36 ends at `recipe_date midnight + 24h`, which is exactly what `product_period()` expects for the first window.
- **Member consistency**: Must ensure previous and current day runs have the same ensemble members (should be automatic since both use 12Z ENS).
- **File availability**: Previous day data must be available; add error handling for missing files.
- **Reference**: See [MOGREPS implementation](file:///home/users/prince.xavier/MJO/SALMON_v2/SALMON_CORE/salmon/modules/coldsurge/mogreps_tasks.py:421-437) for a working example.

## Status

- [x] Diagnosed the root cause
- [x] Verified MOGREPS workaround implementation
- [ ] Implement `previous_cycle_day` for IFS
- [ ] Add config option to recipe
- [ ] Test with 2026-12-11 and 2026-12-12 runs
- [ ] Update dashboard JSON export to include T+24

## References

- IFS aggregation method: [salmon/modules/coldsurge/ifs_tasks.py:388](file:///home/users/prince.xavier/MJO/SALMON_v2/SALMON_CORE/salmon/modules/coldsurge/ifs_tasks.py:388)
- MOGREPS aggregation method: [salmon/modules/coldsurge/mogreps_tasks.py:365](file:///home/users/prince.xavier/MJO/SALMON_v2/SALMON_CORE/salmon/modules/coldsurge/mogreps_tasks.py:365)
- Previous cycle implementation: [MOGREPS mogreps_tasks.py:421](file:///home/users/prince.xavier/MJO/SALMON_v2/SALMON_CORE/salmon/modules/coldsurge/mogreps_tasks.py:421)
