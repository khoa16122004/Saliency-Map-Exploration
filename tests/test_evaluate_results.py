from pathlib import Path

from evaluate_results import _extract_seed, filter_records
from evaluate_hard_samples import select_hard_samples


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


def test_select_hard_samples_ranks_qd_quality_improvement():
    records = [
        {
            "model": "resnet18",
            "explain_method": "grad_cam",
            "image": "image_a",
            "seed": "0",
            "approach": "ga_lambda_1",
            "quality": 0.1,
        },
        {
            "model": "resnet18",
            "explain_method": "grad_cam",
            "image": "image_a",
            "seed": "0",
            "approach": "qd",
            "quality": 0.8,
        },
        {
            "model": "resnet18",
            "explain_method": "grad_cam",
            "image": "image_b",
            "seed": "0",
            "approach": "ga_lambda_1",
            "quality": 0.4,
        },
        {
            "model": "resnet18",
            "explain_method": "grad_cam",
            "image": "image_b",
            "seed": "0",
            "approach": "qd",
            "quality": 0.6,
        },
    ]

    samples = select_hard_samples(records, 1, "ga_lambda_1", "qd")

    assert len(samples) == 1
    assert samples[0]["image"] == "image_a"
    assert round(samples[0]["quality_gap"], 10) == 0.7


def test_select_hard_samples_excludes_non_improving_pairs():
    records = [
        {
            "model": "resnet18",
            "image": "image",
            "explain_method": "grad_cam",
            "seed": "0",
            "approach": "ga_lambda_1",
            "quality": 0.8,
        },
        {
            "model": "resnet18",
            "image": "image",
            "explain_method": "grad_cam",
            "seed": "0",
            "approach": "qd",
            "quality": 0.7,
        },
    ]

    assert select_hard_samples(records, 50, "ga_lambda_1", "qd") == []
