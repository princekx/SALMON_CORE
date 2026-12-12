"""Extract IFS ensemble OLR/U850/U200 daily fields on the MJO observation grid.

Reads the ECMWF Open Data GRIB2 files written by ``scripts/retrieve_ecmwf_open.py``
(``<YYYYMMDD>T<HH>00Z-{u,v,ttr}.grib2``) and returns, per member, 7 daily
fields on the 2.5 degree analysis grid (73 x 145, lat -90..90, lon 0..360, cyclic point included).

The analysis ends on the init date D (its last daily value is the mean over
D 00-24 UTC, i.e. forecast steps 0-24), so forecast day k (1..7) is calendar day
D+k, the 24 h window (24k, 24k+24]:
  * OLR = -(ttr(24k+24) - ttr(24k)) / 86400   (ttr is accumulated, J m-2, upward negative)
  * U850/U200 = mean of the four 6-hourly steps in the window
"""
import logging
import os

import eccodes
import numpy as np

logger = logging.getLogger(__name__)

NDAYS = 7
STEP_HOURS = 6
LEVELS = {"u850": 850, "u200": 200}

# 0.25 degree open-data grid: lat 90..-90 (721), lon starting at 180 (1440).
_LAT_IDX = np.arange(0, 721, 10)[::-1]               # lat -90..90 every 2.5 deg
_LON_IDX = (np.arange(0, 360.1, 2.5) - 180) % 360 / 0.25  # grid column of each 2.5 deg lon


def _grid_columns():
    return np.round(_LON_IDX).astype(int) % 1440


def _scan(path, wanted_steps, level=None):
    """Return {member: {step: 73x145 array}} for the requested steps."""
    out = {}
    cols = _grid_columns()
    with open(path, "rb") as fh:
        while True:
            gid = eccodes.codes_grib_new_from_file(fh)
            if gid is None:
                break
            try:
                step = eccodes.codes_get(gid, "step")
                if step not in wanted_steps:
                    continue
                if level is not None and eccodes.codes_get(gid, "level") != level:
                    continue
                member = int(eccodes.codes_get(gid, "number"))
                vals = eccodes.codes_get_values(gid).reshape(721, 1440)
                out.setdefault(member, {})[step] = vals[_LAT_IDX][:, cols].astype(np.float32)
            finally:
                eccodes.codes_release(gid)
    return out


def load_ifs_mjo_fields(bucket, date, cycle="00"):
    """Return {member_id (str): {"olr","u850","u200": array (7, 73, 145)}}."""
    stamp = f"{date:%Y%m%d}T{cycle}00Z"
    ttr_steps = {24 * k for k in range(1, NDAYS + 2)}
    wind_steps = {24 * k + s for k in range(1, NDAYS + 1)
                  for s in range(STEP_HOURS, 25, STEP_HOURS)}

    ttr = _scan(os.path.join(bucket, f"{stamp}-ttr.grib2"), ttr_steps)
    winds = {}
    u_file = os.path.join(bucket, f"{stamp}-u.grib2")
    for name, level in LEVELS.items():
        winds[name] = _scan(u_file, wind_steps, level=level)

    members = {}
    for mem in sorted(ttr):
        if any(mem not in winds[n] for n in LEVELS):
            logger.warning("IFS member %d missing wind data; skipped", mem)
            continue
        if set(ttr[mem]) != ttr_steps or any(set(winds[n][mem]) != wind_steps for n in LEVELS):
            logger.warning("IFS member %d has incomplete steps; skipped", mem)
            continue
        olr = np.stack([-(ttr[mem][24 * k + 24] - ttr[mem][24 * k]) / 86400.0
                        for k in range(1, NDAYS + 1)])
        fields = {"olr": olr}
        for name in LEVELS:
            fields[name] = np.stack([
                np.mean([winds[name][mem][24 * k + s]
                         for s in range(STEP_HOURS, 25, STEP_HOURS)], axis=0)
                for k in range(1, NDAYS + 1)])
        members[f"{mem:03d}"] = fields
    return members
