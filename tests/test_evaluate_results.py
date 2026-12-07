from pathlib import Path

from evaluate_results import _extract_seed, filter_records


def test_extract_seed_prefers_seed_directory():
    summary_path = Path("outputs") / "seed_7" / "resnet18" / "summary.json"

    assert _extract_seed(summary_path, {"seed": 12}) == "7"


def test_extract_seed_falls_back_to_summary():
    summary_path = Path("outputs") / "resnet18" / "summary.json"

    assert _extract_seed(summary_path, {"seed": 12}) == "12"


def test_filter_records_accepts_multiple_models_and_seeds():
    records = [
        {"model": "resnet18", "seed": "0"},
        {"model": "vgg16", "seed": "1"},
        {"model": "densenet121", "seed": "0"},
    ]

    assert filter_records(records, ["RESNET18", "vgg16"], [0]) == [
        {"model": "resnet18", "seed": "0"}
    ]
