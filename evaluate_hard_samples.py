"""Evaluate the samples where a GA baseline trails the QD approach most.

Hardness is measured as `QD quality - baseline quality`. Records are paired by
model, explanation method, image, and seed before the top samples are selected.

Usage:
    python evaluate_hard_samples.py \
        --results-root outputs/qd_comparison \
        --top-samples 50
"""

import argparse
import csv
import json
from pathlib import Path

from tqdm.auto import tqdm

from evaluate_results import (
    aggregate,
    collect_records,
    filter_records,
    write_csv,
    write_latex,
)


def parse_args():
    parser = argparse.ArgumentParser(
        description="Evaluate the samples where GA quality lags QD quality most"
    )
    parser.add_argument(
        "--results-root",
        nargs="+",
        type=Path,
        required=True,
        help="One or more result roots produced by run_batch.py / run_sample.py",
    )
    parser.add_argument("--output-dir", type=Path, default=Path("evaluation_hard"))
    parser.add_argument(
        "--top-samples",
        type=int,
        default=50,
        help="Maximum number of hard samples to evaluate (default: 50)",
    )
    parser.add_argument(
        "--models",
        "--model",
        nargs="+",
        metavar="MODEL",
        help="Evaluate only the selected model(s)",
    )
    parser.add_argument(
        "--seeds",
        "--seed",
        nargs="+",
        type=int,
        metavar="SEED",
        help="Evaluate only the selected seed(s)",
    )
    parser.add_argument(
        "--baseline",
        default="ga_lambda_1",
        help="GA approach used to rank hard samples",
    )
    parser.add_argument(
        "--ours",
        default="qd",
        help="Proposed approach used to rank hard samples",
    )
    args = parser.parse_args()
    if args.top_samples < 1:
        parser.error("--top-samples must be positive")
    return args


def _sample_key(record):
    return (
        record.get("model"),
        record.get("explain_method"),
        record.get("image"),
        record.get("seed"),
    )


def select_hard_samples(records, top_samples, baseline, ours):
    by_key = {}
    for record in tqdm(records, desc="Pairing samples", unit="run"):
        by_key.setdefault(_sample_key(record), {})[record["approach"]] = record

    hard_samples = []
    for key, approaches in tqdm(
        by_key.items(), desc="Ranking hard samples", unit="sample"
    ):
        baseline_record = approaches.get(baseline)
        ours_record = approaches.get(ours)
        if baseline_record is None or ours_record is None:
            continue
        baseline_quality = baseline_record.get("quality")
        ours_quality = ours_record.get("quality")
        if baseline_quality is None or ours_quality is None:
            continue
        gap = float(ours_quality) - float(baseline_quality)
        if gap <= 0:
            continue
        model, explain_method, image, seed = key
        hard_samples.append(
            {
                "model": model,
                "explain_method": explain_method,
                "image": image,
                "seed": seed,
                "baseline_approach": baseline,
                "baseline_quality": float(baseline_quality),
                "ours_approach": ours,
                "ours_quality": float(ours_quality),
                "quality_gap": gap,
            }
        )

    hard_samples.sort(
        key=lambda sample: (
            -sample["quality_gap"],
            sample["baseline_quality"],
            sample["model"] or "",
            sample["explain_method"] or "",
            sample["image"] or "",
            sample["seed"] or "",
        )
    )
    selected = hard_samples[:top_samples]
    for rank, sample in enumerate(selected, start=1):
        sample["rank"] = rank
    return selected


def _selected_record_keys(hard_samples):
    return {
        (
            sample["model"],
            sample["explain_method"],
            sample["image"],
            sample["seed"],
        )
        for sample in hard_samples
    }


def _write_hard_samples(samples, output_path):
    fields = [
        "rank",
        "model",
        "explain_method",
        "image",
        "seed",
        "baseline_approach",
        "baseline_quality",
        "ours_approach",
        "ours_quality",
        "quality_gap",
    ]
    with open(output_path, "w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=fields)
        writer.writeheader()
        writer.writerows(samples)


def main():
    args = parse_args()
    records = collect_records(args.results_root)
    if not records:
        raise SystemExit("No summary.json records found under the given roots")
    records = filter_records(records, args.models, args.seeds)
    if not records:
        raise SystemExit("No records matched the selected model/seed filters")

    hard_samples = select_hard_samples(
        records, args.top_samples, args.baseline, args.ours
    )
    if not hard_samples:
        raise SystemExit(
            f"No paired samples where {args.ours} has higher quality than "
            f"{args.baseline}"
        )

    selected_keys = _selected_record_keys(hard_samples)
    selected_records = [
        record for record in records if _sample_key(record) in selected_keys
    ]
    rows = aggregate(selected_records)

    args.output_dir.mkdir(parents=True, exist_ok=True)
    hard_json_path = args.output_dir / "hard_samples.json"
    hard_csv_path = args.output_dir / "hard_samples.csv"
    json_path = args.output_dir / "evaluation_summary.json"
    csv_path = args.output_dir / "evaluation_summary.csv"
    tex_path = args.output_dir / "comparison_table.tex"

    with open(hard_json_path, "w", encoding="utf-8") as handle:
        json.dump(hard_samples, handle, indent=2, ensure_ascii=False)
    _write_hard_samples(hard_samples, hard_csv_path)
    with open(json_path, "w", encoding="utf-8") as handle:
        json.dump(
            {"hard_samples": hard_samples, "per_run": selected_records, "aggregated": rows},
            handle,
            indent=2,
            ensure_ascii=False,
        )
    write_csv(rows, csv_path)
    write_latex(rows, tex_path, args.baseline, args.ours)

    print(f"hard_samples: {len(hard_samples)}")
    print(f"runs_collected: {len(selected_records)}")
    print(f"groups: {len(rows)}")
    print(f"saved_hard_json: {hard_json_path}")
    print(f"saved_hard_csv: {hard_csv_path}")
    print(f"saved_json: {json_path}")
    print(f"saved_csv: {csv_path}")
    print(f"saved_latex: {tex_path}")


if __name__ == "__main__":
    main()
