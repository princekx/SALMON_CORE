import json

from scripts.build_dashboard import find_json_products, wrap_ensmean_json


def test_find_json_products_includes_gpm_ensemble_mean(tmp_path):
    source = (
        tmp_path / "gpm" / "coldsurge" / "plot_ens" / "json_ensmean"
        / "20261208" / "Cold_surge_GPM_EnsMean_20261208.json"
    )
    source.parent.mkdir(parents=True)
    source.write_text("{}", encoding="utf-8")

    products = find_json_products(str(tmp_path), "gpm")

    assert products["ensmean"]["20261208"] == str(source)


def _read_wrapped_payload(path):
    content = path.read_text(encoding="utf-8")
    return json.loads(content[content.index("]=") + 2:-1])


def test_wrap_ensmean_json_splits_wind_fields(tmp_path):
    source = tmp_path / "source.json"
    main = tmp_path / "main.js"
    wind = tmp_path / "wind.js"
    source.write_text(json.dumps({
        "model": "mogreps",
        "forecast_start": "20261207",
        "longitude": [100, 100.5],
        "latitude": [0, 0.5],
        "wind_longitude": [99.75, 100.25, 100.75],
        "wind_latitude": [0.75, 0.25, -0.25],
        "products": [
            {
                "lead_hours": 24,
                "precip_mean_flat": [1, 2],
                "u850_mean_flat": [3, 4, 5, 6, 7, 8, 9, 10, 11],
                "v850_mean_flat": [5, 6, 7, 8, 9, 10, 11, 12, 13],
            },
            {
                "lead_hours": 48,
                "precip_mean_flat": [7, 8],
                "u850_mean_flat": [9, 10, 11, 12, 13, 14, 15, 16, 17],
                "v850_mean_flat": [11, 12, 13, 14, 15, 16, 17, 18, 19],
            },
        ],
    }), encoding="utf-8")

    has_wind = wrap_ensmean_json(
        source, main, wind, "mogreps/ensmean/20261207", "mogreps/wind/20261207"
    )

    assert has_wind
    main_payload = _read_wrapped_payload(main)
    wind_payload = _read_wrapped_payload(wind)
    assert all(
        "u850_mean_flat" not in product and "v850_mean_flat" not in product
        for product in main_payload["products"]
    )
    assert [p["lead_hours"] for p in wind_payload["products"]] == [24, 48]
    assert wind_payload["longitude"] == [99.75, 100.25, 100.75]
    assert wind_payload["latitude"] == [0.75, 0.25, -0.25]
    assert wind_payload["products"][0]["u850_mean_flat"] == [
        3, 4, 5, 6, 7, 8, 9, 10, 11
    ]
    assert wind_payload["products"][1]["v850_mean_flat"] == [
        11, 12, 13, 14, 15, 16, 17, 18, 19
    ]


def test_wrap_ensmean_json_infers_legacy_wind_axes(tmp_path):
    source = tmp_path / "source.json"
    main = tmp_path / "main.js"
    wind = tmp_path / "wind.js"
    source.write_text(json.dumps({
        "longitude": [10, 11, 12],
        "latitude": [-1, 0],
        "products": [{
            "lead_hours": 24,
            "precip_mean_flat": list(range(6)),
            "u850_mean_flat": list(range(12)),
            "v850_mean_flat": list(range(12)),
        }],
    }), encoding="utf-8")

    has_wind = wrap_ensmean_json(
        source, main, wind, "model/ensmean/date", "model/wind/date"
    )

    wind_payload = _read_wrapped_payload(wind)
    assert has_wind
    assert len(wind_payload["latitude"]) * len(wind_payload["longitude"]) == 12
    assert wind_payload["longitude"] == [9.5, 10.5, 11.5, 12.5]
