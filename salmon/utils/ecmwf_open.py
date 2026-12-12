"""Small byte-range helpers shared by ECMWF Open Data retrieval workflows."""
import json
import logging
import time
import urllib.error
import urllib.request

BASE = "https://data.ecmwf.int/forecasts"
AWS_BASE = "https://ecmwf-forecasts.s3.eu-central-1.amazonaws.com"
AWS_CDN_BASE = "https://d2zvc0wgha4k2l.cloudfront.net"
logger = logging.getLogger(__name__)


def http(url, headers=None, method="GET", retries=4, timeout=120):
    last = None
    for i in range(retries):
        try:
            req = urllib.request.Request(url, headers=headers or {}, method=method)
            with urllib.request.urlopen(req, timeout=timeout) as response:
                return response.read() if method == "GET" else response.status
        except urllib.error.HTTPError as exc:
            if exc.code == 404:
                raise
            last = exc
        except (urllib.error.URLError, TimeoutError, ConnectionError) as exc:
            last = exc
        if i + 1 < retries:
            delay = 30 * 2**i if isinstance(last, urllib.error.HTTPError) and last.code == 503 else 5 * (i + 1)
            logger.warning("Request failed for %s: %s; retrying in %s seconds", url, last, delay)
            time.sleep(delay)
    raise last


def fetch_step(cfg, stamp, step, wanted):
    """Return parameter chunks and message counts for one forecast step."""
    day, hh = stamp[:8], stamp[9:11]
    base = cfg.get("base", BASE).rstrip("/")
    stream = cfg.get("stream", "enfo")
    suffixes = cfg["suffix"] if isinstance(cfg["suffix"], list) else [cfg["suffix"]]
    out = {param: [] for param in wanted}
    for suffix in suffixes:
        url = f"{base}/{day}/{hh}z/{cfg['path']}/{day}{hh}0000-{step}h-{stream}-{suffix}"
        index = http(url + ".index").decode().splitlines()
        ranges = {param: [] for param in wanted}
        for line in index:
            message = json.loads(line)
            param = message["param"]
            if param not in wanted:
                continue
            levels = wanted[param]
            if levels is not None and str(message.get("levelist")) not in levels:
                continue
            ranges[param].append((message["_offset"], message["_length"]))
        for param, offsets in ranges.items():
            offsets.sort()
            merged = []
            for offset, length in offsets:
                if merged and merged[-1][0] + merged[-1][1] == offset:
                    merged[-1][1] += length
                else:
                    merged.append([offset, length])
            for offset, length in merged:
                data = http(url + ".grib2", {"Range": f"bytes={offset}-{offset + length - 1}"})
                if len(data) != length:
                    raise IOError(f"short read {param} step {step}: {len(data)} != {length}")
                out[param].append(data)
            out[param + "#n"] = out.get(param + "#n", 0) + len(offsets)
    return out
