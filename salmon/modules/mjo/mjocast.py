"""MJOcast's ERA5-reference, inclusive 120-day-filter RMM method.

The reference is prepared once using the same multivariate EOF solver as
MJOcast. Forecast projection does not refit EOFs or subtract a training mean.
"""
from dataclasses import dataclass
import hashlib
import json
import os
from pathlib import Path

import numpy as np
import pandas as pd
import xarray as xr

METHOD = "mjocast-era5-1960-2022-v1"
UPSTREAM_COMMIT = "326fd9f2019c8f364bedf81cc73d7c97b6b461b3"
VARIABLES = ("olr", "u850", "u200")
OBS_VARIABLES = ("olr", "uwnd850", "uwnd200")
LONGITUDES = np.arange(0, 360.1, 2.5)
REFERENCE_FILE = "mjocast_reference.nc"
SOURCE_HASHES = {
    "ERA5_climo.nc": "8dae3b626cdb33ceb724fd525816ebbc7dae38fac523320a03ebbb99b06272e9",
    "ERA5_Meridional_Mean_Anomaly_Filtered120.nc":
        "d8a946eec3add1618e52740d5547cd37a53a44da3001875f6002764216551671",
}


def archive_directory(base, date, method="mjocast"):
    if method not in ("mjocast", "native"):
        raise ValueError(f"Unknown MJO method: {method}")
    parts = ("mjo", "mjocast", "rmms") if method == "mjocast" else ("mjo", "rmms")
    return os.path.join(base, *parts, date.strftime("%Y%m%d"))


def file_hash(path):
    digest = hashlib.sha256()
    with open(path, "rb") as stream:
        for chunk in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def prepare_reference(source_dir, destination):
    """Prepare a compact reference from checksum-verified upstream data."""
    from eofs.multivariate.standard import MultivariateEof

    source_dir, destination = Path(source_dir), Path(destination)
    for name, expected in SOURCE_HASHES.items():
        if file_hash(source_dir / name) != expected:
            raise ValueError(f"Unexpected MJOcast reference checksum: {source_dir / name}")
    with xr.open_dataset(source_dir / "ERA5_Meridional_Mean_Anomaly_Filtered120.nc") as source:
        training_dates = [str(source.time.values[0]), str(source.time.values[-1])]
        # Upstream interpolation assigns zero beyond 359E, including the cyclic endpoint.
        interpolated = source.interp(lon=LONGITUDES[:-1]).load()
    fields, norms = [], []
    for name in OBS_VARIABLES:
        values = interpolated[name].transpose("time", "lon").values
        if not np.isfinite(values).all():
            raise ValueError(f"Missing ERA5 training data for {name}")
        values = np.column_stack([values, np.zeros(len(values))])
        norm = np.sqrt(values.var(axis=0).mean())
        fields.append(values / norm)
        norms.append(norm)
    solver = MultivariateEof(fields)
    patterns = np.stack(solver.eofs(neofs=2), axis=1)
    peaks = np.argmax(np.abs(patterns[:, 0]), axis=1)
    order = np.argsort(peaks)[::-1]
    signs = np.array([
        -np.sign(patterns[order[0], 0, peaks[order[0]]]),
        np.sign(patterns[order[1], 0, peaks[order[1]]]),
    ])
    with xr.open_dataset(source_dir / "ERA5_climo.nc") as source:
        endpoint = source.isel(lon=[0]).assign_coords(lon=[360.0])
        climatology = xr.concat([source, endpoint], dim="lon").interp(lon=LONGITUDES).load()
    dataset = xr.Dataset(
        {
            "eof": (("component", "variable", "longitude"),
                    patterns[order] * signs[:, None, None]),
            "normalization": ("variable", norms),
            "eigenvalue": ("component", solver.eigenvalues(neigs=2)[order]),
            "climatology": (("dayofyear", "variable", "longitude"),
                            np.stack([climatology[name].values for name in OBS_VARIABLES], axis=1)),
        },
        coords={"component": [1, 2], "variable": list(VARIABLES),
                "longitude": LONGITUDES, "dayofyear": climatology.dayofyear.values},
        attrs={
            "method": METHOD, "upstream_commit": UPSTREAM_COMMIT,
            "upstream_url": "https://github.com/WillyChap/MJOcast",
            "training_start": training_dates[0], "training_end": training_dates[1],
            "source_sha256": json.dumps(SOURCE_HASHES, sort_keys=True),
            "orientation_order": json.dumps(order.tolist()),
            "orientation_signs": json.dumps(signs.tolist()),
        },
    )
    destination.mkdir(parents=True, exist_ok=True)
    temporary = destination / f"{REFERENCE_FILE}.tmp"
    try:
        dataset.to_netcdf(temporary)
        Reference.load_file(temporary)
        os.replace(temporary, destination / REFERENCE_FILE)
    finally:
        if temporary.exists():
            temporary.unlink()
    return destination / REFERENCE_FILE


@dataclass
class Reference:
    climatology: np.ndarray
    eof: np.ndarray
    normalization: np.ndarray
    eigenvalue: np.ndarray
    provenance: dict

    @classmethod
    def load(cls, directory):
        if not directory:
            raise ValueError("Set mjo.reference_dir and run scripts/prepare_mjocast_reference.py first")
        path = Path(directory) / REFERENCE_FILE
        if not path.is_file():
            raise FileNotFoundError(f"Missing {path}; run scripts/prepare_mjocast_reference.py first")
        return cls.load_file(path)

    @classmethod
    def load_file(cls, path):
        with xr.open_dataset(path) as source:
            if source.attrs.get("method") != METHOD:
                raise ValueError(f"Unrecognized MJOcast reference: {path}")
            np.testing.assert_array_equal(source.longitude, LONGITUDES)
            np.testing.assert_array_equal(source.variable, VARIABLES)
            np.testing.assert_array_equal(source.dayofyear, np.arange(1, 367))
            climate = source.climatology.transpose("dayofyear", "variable", "longitude").values
            eof = source.eof.transpose("component", "variable", "longitude").values
            norm, eig = source.normalization.values, source.eigenvalue.values
            if (eof.shape != (2, 3, 145) or norm.shape != (3,) or eig.shape != (2,)
                    or not all(np.isfinite(value).all() for value in (climate, eof, norm, eig))
                    or np.any(norm <= 0) or np.any(eig <= 0)):
                raise ValueError(f"Invalid MJOcast reference arrays: {path}")
            if not np.all(eof[:, :, -1] == 0):
                raise ValueError(f"Nonzero cyclic endpoint in MJOcast EOFs: {path}")
            provenance = {**source.attrs, "reference_sha256": file_hash(path)}
            return cls(climate.copy(), eof.copy(), norm.copy(), eig.copy(), provenance)

    def compute(self, fields, dates, analysis_days, history_days=40, forecast_days=7):
        """Return the existing SALMON plotting-table schema for one member."""
        dates = pd.DatetimeIndex(dates)
        fields = np.asarray(fields)
        if (fields.shape != (len(dates), 3, 145)
                or not np.isfinite(fields).all()):
            raise ValueError("MJOcast requires finite daily OLR/U850/U200 on the reference grid")
        if (analysis_days < history_days + 120 or len(dates) != analysis_days + forecast_days
                or not dates.equals(pd.date_range(dates[0], periods=len(dates)))):
            raise ValueError("MJOcast requires consecutive daily history, including 120 days before plotted dates")
        anomalies = fields - self.climatology[dates.dayofyear.to_numpy() - 1]
        start = analysis_days - history_days
        filtered = np.stack([
            anomalies[index] - anomalies[index - 119:index + 1].mean(axis=0)
            for index in range(start, len(dates))
        ])
        normalized = filtered / self.normalization[None, :, None]
        normalized[:, :, -1] = 0
        pcs = np.einsum("tvl,cvl->tc", normalized, self.eof) / np.sqrt(self.eigenvalue)
        selected_dates = dates[start:]
        angles = np.degrees(np.arctan2(pcs[:, 1], pcs[:, 0]))
        return pd.DataFrame({
            "year": selected_dates.year, "month": selected_dates.month, "day": selected_dates.day,
            "rmm1": pcs[:, 0], "rmm2": pcs[:, 1],
            "phase": ((np.floor((angles + 180) / 45).astype(int) % 8) + 1),
            "amp": np.hypot(pcs[:, 0], pcs[:, 1]),
            "label": ["analysis"] * history_days + ["forecast"] * forecast_days,
        })
