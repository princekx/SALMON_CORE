#!/usr/bin/env python3
"""Build the standalone SALMON dashboard (opens from disk, no server, offline).

Copies salmon/dashboard (shell page, cold-surge map page, vendored libraries)
to --out, wraps the cold-surge JSON products as <script>-loadable .js files,
copies the Bokeh HTML plots (rewriting their CDN BokehJS URL to a local copy),
and writes manifest.js describing everything.

Usage: build_dashboard.py [--root DIR] [--out DIR] [--days N] [--models m ...]
"""
import argparse
import json
import math
import os
import re
import shutil
import sys
import urllib.request

HERE = os.path.dirname(os.path.abspath(__file__))
SRC = os.path.join(HERE, "..", "salmon", "dashboard")

# cold-surge JSON layer -> (subdirectory of <model>/coldsurge/plot_ens, filename regex)
JSON_LAYERS = {
    "probability": ("prob", re.compile(r"^Cold_surge_(?:[A-Za-z]+_)?ProbMaps_(\d{8})\.json$")),
    "ensmean": ("json_ensmean", re.compile(r"^Cold_surge_(?:[A-Za-z]+_)?EnsMean_(\d{8})\.json$")),
}

BOKEH_RX = re.compile(rb"https://cdn\.bokeh\.org/bokeh/release/(bokeh(?:-[a-z]+)?)-(\d+\.\d+\.\d+)\.min\.js")

# Bokeh HTML products. `path` is relative to <root>/<model>; `dirrx` matches the
# per-date directory (None = files sit directly in `path`); `filerx` matches the
# files. The date comes from a "date" group in either. Other named groups become
# frame fields (lead, run, level, layer, thr) that the dashboard turns into menus.
HTML_PRODUCTS = [
    dict(id="mjo", title="MJO (RMM)", models=["mogreps", "glosea"],
         path="mjo/plot_ens", dirrx=None,
         filerx=r"^[A-Za-z]+_(?P<date>\d{8})\.html$"),
    dict(id="eqwaves", title="Equatorial waves", models=["mogreps", "ifs"],
         path="eqwaves/plot_ens", dirrx=r"^(?P<date>\d{8})_(?P<run>\d{2})$",
         filerx=r"^AllWaves_(?P<level>\d+)_EnsProb_\d{8}_\d{2}Z_T(?P<lead>-?\d+)h\.html$"),
    dict(id="indices", title="Monsoon indices", models=["mogreps"],
         path="indices/plot_ens", dirrx=r"^(?P<date>\d{8})$",
         filerx=r"^Monsoon_indices_\d{8}\.html$"),
    dict(id="convlines", title="Convergence lines", models=["mogreps"],
         path="convlines/plot_ens", dirrx=r"^(?P<date>\d{8})$",
         filerx=r"^ConvLines_ProbMaps_\d{8}_T(?P<lead>-?\d+)h\.html$"),
    dict(id="gpm", title="GPM observations", models=["gpm"],
         path="coldsurge/plot_ens", dirrx=r"^(?P<date>\d{8})$",
         filerx=r"^Cold_surge_GPM_DailyMean_\d{8}\.html$"),
    dict(id="glosea_cs", title="GLOSEA cold surge", models=["glosea"],
         path="plot_ens_new", dirrx=r"^(?P<date>\d{8})$",
         filerx=r"^Cold_surge_(?P<layer>EnsMean|ProbMaps)_\d{8}_T(?P<lead>\d+)h(?:_Pr(?P<thr>[\d.]+))?\.html$"),
]


def find_json_products(root, model):
    base = os.path.join(root, model, "coldsurge", "plot_ens")
    found = {}
    for layer, (sub, rx) in JSON_LAYERS.items():
        d = os.path.join(base, sub)
        if not os.path.isdir(d):
            continue
        for date in os.listdir(d):
            ddir = os.path.join(d, date)
            if not os.path.isdir(ddir):
                continue
            for f in os.listdir(ddir):
                m = rx.match(f)
                if m and m.group(1) == date:
                    found.setdefault(layer, {})[date] = os.path.join(ddir, f)
    return found


def find_html_frames(root, model, spec):
    """Return {date: [frame dicts with 'src' plus lead/run/level/layer/thr]}."""
    base = os.path.join(root, model, spec["path"])
    if not os.path.isdir(base):
        return {}
    filerx = re.compile(spec["filerx"])
    dirrx = re.compile(spec["dirrx"]) if spec["dirrx"] else None
    out = {}
    for entry in sorted(os.listdir(base)):
        path = os.path.join(base, entry)
        if dirrx:
            dm = dirrx.match(entry)
            if not dm or not os.path.isdir(path):
                continue
            files = [(f, os.path.join(path, f), dm.groupdict()) for f in os.listdir(path)]
        else:
            files = [(entry, path, {})] if os.path.isfile(path) else []
        for f, fp, dinfo in files:
            m = filerx.match(f)
            if not m:
                continue
            info = {**dinfo, **{k: v for k, v in m.groupdict().items() if v is not None}}
            date = info.pop("date", None)
            if date is None:
                continue
            lead = info.pop("lead", None)
            frame = {"src": fp, "lead": int(lead) if lead is not None else None}
            for k, v in info.items():
                frame[k] = float(v) if k == "thr" else v
            out.setdefault(date, []).append(frame)
    return out


def wrap_json(src, dst, key):
    """Write window.SALMON_DATA[key] = <json>; without parsing the JSON."""
    with open(src, "rb") as fi, open(dst, "wb") as fo:
        fo.write(f'(window.SALMON_DATA=window.SALMON_DATA||{{}})["{key}"]='.encode())
        shutil.copyfileobj(fi, fo)
        fo.write(b";")


def wrap_payload(payload, dst, key):
    with open(dst, "w", encoding="utf-8") as fo:
        fo.write(f'(window.SALMON_DATA=window.SALMON_DATA||{{}})["{key}"]=')
        json.dump(payload, fo, separators=(",", ":"))
        fo.write(";")


def infer_wind_shape(longitude, latitude, value_count):
    source_nx = len(longitude)
    source_ny = len(latitude)
    if source_nx < 1 or source_ny < 1:
        raise ValueError("cannot infer wind grid shape without precipitation axes")
    if value_count == source_nx * source_ny:
        return source_ny, source_nx

    candidates = []
    for rows in range(1, math.isqrt(value_count) + 1):
        if value_count % rows:
            continue
        columns = value_count // rows
        for ny, nx in ((rows, columns), (columns, rows)):
            lon_scale = nx / source_nx
            lat_scale = ny / source_ny
            score = abs(math.log(lon_scale / lat_scale))
            candidates.append((score, ny, nx))
    if not candidates:
        raise ValueError(f"cannot infer wind grid shape for {value_count} values")
    _, ny, nx = min(candidates)
    return ny, nx


def resize_axis(axis, count):
    if len(axis) == count:
        return list(axis)
    if len(axis) < 2 or count < 2:
        raise ValueError("cannot infer wind coordinates from a single-point axis")

    start = float(axis[0])
    end = float(axis[-1])
    if count > len(axis):
        half_step = (float(axis[1]) - float(axis[0])) / 2
        start -= half_step
        end += half_step
    return [start + (end - start) * i / (count - 1) for i in range(count)]


def wrap_ensmean_json(src, dst, wind_dst, key, wind_key):
    with open(src, encoding="utf-8") as fi:
        payload = json.load(fi)

    products = payload.get("products")
    if not isinstance(products, list):
        raise ValueError(f"{src} does not contain a products list")

    wind_longitude = payload.pop("wind_longitude", None)
    wind_latitude = payload.pop("wind_latitude", None)
    longitude = payload.get("longitude", [])
    latitude = payload.get("latitude", [])
    wind_products = []
    for product in products:
        u_wind = product.pop("u850_mean_flat", None)
        v_wind = product.pop("v850_mean_flat", None)
        if u_wind is not None or v_wind is not None:
            if not isinstance(u_wind, list) or not isinstance(v_wind, list) or len(u_wind) != len(v_wind):
                raise ValueError(f"{src} has incomplete or mismatched wind components")
            wind_ny, wind_nx = infer_wind_shape(longitude, latitude, len(u_wind))
            if wind_longitude is None:
                wind_longitude = resize_axis(longitude, wind_nx)
            if wind_latitude is None:
                wind_latitude = resize_axis(latitude, wind_ny)
            if len(wind_longitude) * len(wind_latitude) != len(u_wind):
                raise ValueError(f"{src} wind axes do not match wind grid values")
            wind_products.append({
                "lead_hours": product.get("lead_hours"),
                "u850_mean_flat": u_wind,
                "v850_mean_flat": v_wind,
            })

    wrap_payload(payload, dst, key)
    if wind_products:
        wind_payload = {
            "model": payload.get("model"),
            "forecast_start": payload.get("forecast_start"),
            "longitude": wind_longitude,
            "latitude": wind_latitude,
            "products": wind_products,
        }
        wrap_payload(wind_payload, wind_dst, wind_key)
        return True
    return False


def ensure_bokeh(out, name, version):
    dst = os.path.join(out, "vendor", "bokeh", f"{name}-{version}.min.js")
    if os.path.exists(dst):
        return
    os.makedirs(os.path.dirname(dst), exist_ok=True)
    try:
        import bokeh
        local = os.path.join(os.path.dirname(bokeh.__file__), "server", "static", "js", f"{name}.min.js")
        if bokeh.__version__ == version and os.path.exists(local):
            shutil.copyfile(local, dst)
            return
    except ImportError:
        pass
    url = f"https://cdn.bokeh.org/bokeh/release/{name}-{version}.min.js"
    try:
        with urllib.request.urlopen(url, timeout=60) as r, open(dst, "wb") as f:
            shutil.copyfileobj(r, f)
    except OSError as e:
        print(f"WARNING: cannot fetch {url}: {e}")


def copy_html(src, dst, out, needed):
    """Copy a Bokeh HTML file, pointing its BokehJS script tags at vendor/bokeh."""
    rel = os.path.relpath(os.path.join(out, "vendor", "bokeh"), os.path.dirname(dst)).encode()

    def sub(m):
        needed.add((m.group(1).decode(), m.group(2).decode()))
        return rel + b"/" + m.group(1) + b"-" + m.group(2) + b".min.js"

    with open(src, "rb") as f:
        data = BOKEH_RX.sub(sub, f.read())
    with open(dst, "wb") as f:
        f.write(data)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--root", default=os.path.expandvars("$DATADIR/SALMON/processed_SEA_data"))
    ap.add_argument("--out", default=os.path.expandvars("$DATADIR/SALMON/dashboard"))
    ap.add_argument("--days", type=int, default=7, help="latest N dates per product/model")
    ap.add_argument("--models", nargs="+", default=["mogreps", "ifs", "aifs", "glosea", "gpm"])
    a = ap.parse_args()

    out = os.path.abspath(a.out)
    shutil.copytree(SRC, out, dirs_exist_ok=True)
    for d in ("data", "plots"):
        shutil.rmtree(os.path.join(out, d), ignore_errors=True)

    # Cold-surge Leaflet maps (JSON products loaded as scripts)
    cs_manifest = {}
    wind_manifest = {}
    for model in a.models:
        for layer, files in find_json_products(a.root, model).items():
            for date in sorted(files)[-a.days:]:
                rel = f"data/{model}/{layer}/{date}.js"
                os.makedirs(os.path.dirname(os.path.join(out, rel)), exist_ok=True)
                if layer == "ensmean":
                    wind_rel = f"data/{model}/wind/{date}.js"
                    wind_path = os.path.join(out, wind_rel)
                    os.makedirs(os.path.dirname(wind_path), exist_ok=True)
                    has_wind = wrap_ensmean_json(
                        files[date],
                        os.path.join(out, rel),
                        wind_path,
                        f"{model}/{layer}/{date}",
                        f"{model}/wind/{date}",
                    )
                    if has_wind:
                        wind_manifest.setdefault(model, {})[date] = wind_rel
                else:
                    wrap_json(files[date], os.path.join(out, rel), f"{model}/{layer}/{date}")
                cs_manifest.setdefault(model, {}).setdefault(layer, {})[date] = rel

    products = []
    if cs_manifest:
        products.append({"id": "coldsurge", "title": "Cold surge maps", "kind": "page",
                         "src": "coldsurge.html"})

    needed = set()
    html_count = 0
    for spec in HTML_PRODUCTS:
        models = {}
        for model in spec["models"]:
            if model not in a.models and model != "gpm":
                continue
            by_date = find_html_frames(a.root, model, spec)
            for date in sorted(by_date)[-a.days:]:
                frames = []
                for fr in sorted(by_date[date], key=lambda f: (f.get("run", ""), f["lead"] or 0, f["src"])):
                    run = fr.get("run", "")
                    sub = date + (f"_{run}" if run else "")
                    rel = f"plots/{spec['id']}/{model}/{sub}/{os.path.basename(fr['src'])}"
                    dst = os.path.join(out, rel)
                    os.makedirs(os.path.dirname(dst), exist_ok=True)
                    copy_html(fr.pop("src"), dst, out, needed)
                    html_count += 1
                    frames.append({**fr, "file": rel})
                models.setdefault(model, {})[date] = frames
        if models:
            products.append({"id": spec["id"], "title": spec["title"], "kind": "frames", "models": models})

    if not products:
        print(f"No products found under {a.root}")
        return 1

    for name, version in sorted(needed):
        ensure_bokeh(out, name, version)

    with open(os.path.join(out, "manifest.js"), "w") as f:
        f.write("window.SALMON_MANIFEST=" + json.dumps(
            {"defaultModel": next(iter(cs_manifest), None), "models": cs_manifest,
             "wind": wind_manifest}) + ";\n")
        f.write("window.SALMON_DASH=" + json.dumps({"products": products}) + ";\n")

    n_json = sum(len(d) for m in cs_manifest.values() for d in m.values())
    print(f"Dashboard written to {out}")
    print(f"  cold-surge JSON files: {n_json}; Bokeh HTML plots: {html_count}; "
          f"BokehJS versions: {', '.join(sorted({v for _, v in needed})) or 'none'}")
    print("  products: " + ", ".join(p["title"] for p in products))
    print(f"Open {os.path.join(out, 'index.html')} in a browser")
    return 0


if __name__ == "__main__":
    sys.exit(main())
