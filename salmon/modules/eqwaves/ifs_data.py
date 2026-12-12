"""Extract IFS ensemble fields for the EqWaves recipe from ECMWF Open Data GRIB2.

Reads ``<YYYYMMDD>T<HH>00Z-{u,v,gh,tp}.grib2`` (see ``scripts/retrieve_ecmwf_open.py``)
and returns, per member, the 28 six-hourly forecast steps (T+6 .. T+168) on the
EqWaves 1 degree grid (lat -24..24, lon 0..359), with the pressure axis ordered
[200, 850] hPa like the analysis cubes.

The 1 degree grid points coincide with nodes of the 0.25 degree open-data grid,
so sampling the nodes is identical to linear interpolation.
Precipitation is returned as 6 h amounts in kg m-2 (tp is cumulative, in m).
"""
import logging
import os

import eccodes
import numpy as np

logger = logging.getLogger(__name__)

STEPS = tuple(range(6, 174, 6))
LEVELS = (200, 850)
VARS = {"u": "x_wind", "v": "y_wind", "gh": "geopotential_height"}

LATS = np.arange(-24, 25)
LONS = np.arange(0, 360)
_ROWS = np.round((90 - LATS) / 0.25).astype(int)
_COLS = np.round((LONS - 180) / 0.25).astype(int) % 1440


def _scan(path, steps, levels=None):
    """Return {(member, step, level): 49x360 array} for matching messages."""
    out = {}
    with open(path, "rb") as fh:
        while True:
            gid = eccodes.codes_grib_new_from_file(fh)
            if gid is None:
                break
            try:
                step = eccodes.codes_get(gid, "step")
                if step not in steps:
                    continue
                level = eccodes.codes_get(gid, "level") if levels is not None else 0
                if levels is not None and level not in levels:
                    continue
                member = int(eccodes.codes_get(gid, "number"))
                vals = eccodes.codes_get_values(gid).reshape(721, 1440)
                out[(member, step, level)] = vals[_ROWS][:, _COLS].astype(np.float32)
            finally:
                eccodes.codes_release(gid)
    return out


def load_ifs_eqwaves_fields(bucket, date, cycle="00"):
    """Return {member label ('001'..): {cube var name: array}} for complete members.

    3-D variables have shape (28, 2, 49, 360); precipitation_amount (28, 49, 360).
    """
    stamp = f"{date:%Y%m%d}T{cycle}00Z"
    raw = {}
    for short in VARS:
        raw[short] = _scan(os.path.join(bucket, f"{stamp}-{short}.grib2"), set(STEPS), set(LEVELS))
    tp_steps = {0, *STEPS}
    tp = _scan(os.path.join(bucket, f"{stamp}-tp.grib2"), tp_steps)

    members = sorted({k[0] for k in tp})
    out = {}
    for mem in members:
        try:
            fields = {}
            for short, name in VARS.items():
                fields[name] = np.stack([
                    np.stack([raw[short][(mem, s, lev)] for lev in LEVELS]) for s in STEPS])
            cumulative = np.stack([tp[(mem, s, 0)] for s in [0, *STEPS]]) * 1000.0  # m -> kg m-2
            fields["precipitation_amount"] = np.diff(cumulative, axis=0)
        except KeyError as exc:
            logger.warning("IFS member %d incomplete (%s); skipped", mem, exc)
            continue
        out[f"{mem:03d}"] = fields
    return out
