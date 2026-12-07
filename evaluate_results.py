"""Aggregate batch/sample results into summary tables and LaTeX.

Input: one or more result roots (e.g. outputs/qd_comparison). Every folder
containing a summary.json is treated as one (image, approach) run. Reported
metrics follow common QD practice:

- Coverage: fraction of occupied niches in the archive grid.
- QD Score: sum of niche qualities (empty niches count as zero).
- Spearman: rank correlation between the clean saliency map and the final
  candidate's map (lower = stronger attack).
- Confidence / Jaccard sim / keep-class of the final candidate.

Usage:
    python evaluate_results.py --results-root outputs/qd_comparison \
        --output-dir evaluation
    python evaluate_results.py --results-root outputs/qd_comparison \
        --models resnet18 vgg16 --seeds 0 1 --output-dir evaluation
"""

import argparse
import csv
import json
from collections import defaultdict
from pathlib import Path

import numpy as np
import torch
from scipy.stats import spearmanr
from tqdm.auto import tqdm


def parse_args():
    parser = argparse.ArgumentParser(
        description="Aggregate GA/QD results and emit CSV/JSON/LaTeX tables"
    )
    parser.add_argument(
        "--results-root",
        nargs="+",
        type=Path,
        required=True,
        help="One or more result roots produced by run_batch.py / run_sample.py",
    )
    parser.add_argument("--output-dir", type=Path, default=Path("evaluation"))
    parser.add_argument(
        "--models",
        "--model",
        nargs="+",
        metavar="MODEL",
        help="Evaluate only the selected model(s), e.g. --models resnet18 vgg16",
    )
    parser.add_argument(
        "--seeds",
        "--seed",
        nargs="+",
        type=int,
        metavar="SEED",
        help="Evaluate only the selected seed(s), e.g. --seeds 0 1",
    )
    parser.add_argument(
        "--baseline",
        default="ga_lambda_1",
        help="Approach name treated as the baseline column in the LaTeX table",
    )
    parser.add_argument(
        "--ours",
        default="qd",
        help="Approach name treated as the proposed method",
    )
    return parser.parse_args()


def _find_summaries(roots):
    for root in roots:
        if not root.exists():
            print(f"[WARN] results root not found: {root}")
            continue
        yield from sorted(root.rglob("summary.json"))


def _extract_seed(summary_path, summary=None):
    for parent in summary_path.parents:
        if parent.name.startswith("seed_"):
            return parent.name[len("seed_"):]
    if summary is not None and summary.get("seed") is not None:
        return str(summary["seed"])
    return None


def _load_grid_metrics(approach_dir):
    grid_path = approach_dir / "qd_grid" / "archive_grid.pt"
    if not grid_path.exists():
        return None
    data = torch.load(grid_path, map_location="cpu", weights_only=True)
    quality = data["quality"].float()
    occupancy = data["occupancy"].bool()
    total_cells = quality.numel()
    occupied = int(occupancy.sum())
    filled = torch.nan_to_num(quality, nan=0.0)
    return {
        "coverage": occupied / total_cells,
        "qd_score": float(filled.sum()),
    }


def _load_spearman(approach_dir):
    clean_path = approach_dir / "clean_map.pt"
    elite_path = approach_dir / "elite_map.pt"
    if not clean_path.exists() or not elite_path.exists():
        return None
    clean = torch.load(clean_path, map_location="cpu", weights_only=True)
    elite = torch.load(elite_path, map_location="cpu", weights_only=True)
    clean = clean.float().flatten().numpy()
    elite = elite.float().flatten().numpy()
    if clean.size != elite.size:
        return None
    rho, _ = spearmanr(clean, elite)
    return float(rho) if np.isfinite(rho) else None


def collect_records(roots):
    records = []
    summary_paths = list(_find_summaries(roots))
    for summary_path in tqdm(
        summary_paths, desc="Collecting results", unit="summary"
    ):
        approach_dir = summary_path.parent
        if approach_dir.name == "elites" or approach_dir.parent.name == "elites":
            continue
        with open(summary_path, encoding="utf-8") as handle:
            summary = json.load(handle)
        if "approach" not in summary:
            continue
        record = {
            "seed": _extract_seed(summary_path, summary),
            "model": summary.get("model", "unknown"),
            "explain_method": summary.get("explain_method", "unknown"),
            "approach": summary["approach"],
            "image": summary.get("image"),
            "quality": summary.get("quality"),
            "jaccard_similarity": summary.get("jaccard_similarity"),
            "confidence": summary.get("confidence"),
            "salient_overlap": summary.get("salient_overlap"),
            "dispersion": summary.get("dispersion"),
        }
        grid = _load_grid_metrics(approach_dir)
        if grid:
            record.update(grid)
        spearman = _load_spearman(approach_dir)
        if spearman is not None:
            record["spearman"] = spearman
        records.append(record)
    return records


def filter_records(records, models=None, seeds=None):
    selected_models = {model.casefold() for model in models} if models else None
    selected_seeds = {str(seed) for seed in seeds} if seeds else None
    return [
        record
        for record in records
        if (
            selected_models is None
            or record["model"].casefold() in selected_models
        )
        and (
            selected_seeds is None
            or record.get("seed") in selected_seeds
        )
    ]


AGGREGATED_METRICS = [
    "coverage",
    "qd_score",
    "spearman",
    "quality",
    "jaccard_similarity",
    "confidence",
    "salient_overlap",
    "dispersion",
]


def aggregate(records):
    groups = defaultdict(list)
    for record in records:
        key = (record["model"], record["explain_method"], record["approach"])
        groups[key].append(record)

    rows = []
    for (model, explain_method, approach), members in sorted(groups.items()):
        seed_groups = defaultdict(list)
        for member in members:
            seed_groups[member.get("seed") or "unknown"].append(member)
        row = {
            "model": model,
            "explain_method": explain_method,
            "approach": approach,
            "images": len(members),
        }
        for metric in AGGREGATED_METRICS:
            values = []
            for seed_members in seed_groups.values():
                seed_values = [
                    member[metric]
                    for member in seed_members
                    if member.get(metric) is not None
                ]
                if seed_values:
                    values.append(float(np.mean(seed_values)))
            if values:
                row[f"{metric}_mean"] = float(np.mean(values))
                row[f"{metric}_std"] = float(
                    np.std(values, ddof=1) if len(values) > 1 else 0.0
                )
        row["seeds"] = sum(1 for seed in seed_groups if seed != "unknown")
        rows.append(row)
    return _sort_rows(rows)


def _approach_sort_key(approach):
    if approach.startswith("ga_lambda_"):
        try:
            return (0, float(approach.rsplit("_", 1)[-1]))
        except ValueError:
            return (0, float("inf"))
    return (1, 0.0)


def _sort_rows(rows):
    return sorted(
        rows,
        key=lambda row: (
            row["model"],
            row["explain_method"],
            *_approach_sort_key(row["approach"]),
        ),
    )


def _method_label(approach):
    if approach.startswith("ga_lambda_"):
        value = approach.rsplit("_", 1)[-1]
        return f"GASS ($\\lambda$={value})"
    if approach == "qd":
        return "\\textbf{Ours}"
    return approach.replace("_", " ")


def _model_label(model):
    labels = {
        "resnet18": "ResNet-18",
        "vgg16": "VGG-16",
        "densenet121": "DenseNet-121",
    }
    return labels.get(model.lower(), model)


def _explainer_label(explain_method):
    labels = {
        "simple_gradient": "Simple Gradient",
        "input_gradient": "Input $\\odot$ Gradient",
        "grad_cam": "GradCAM",
        "xgrad_cam": "XGradCAM",
    }
    return labels.get(explain_method, explain_method.replace("_", " ").title())


def _fmt_sub(row, metric, digits=4):
    mean = row.get(f"{metric}_mean")
    std = row.get(f"{metric}_std")
    if mean is None:
        return "--"
    if std is None:
        return f"{mean:.{digits}f}"
    return f"{mean:.{digits}f}$_{{{std:.{digits}f}}}$"


def write_latex(rows, output_path, baseline, ours):
    model_order = ["resnet18", "vgg16", "densenet121"]
    explainer_order = [
        "simple_gradient",
        "input_gradient",
        "grad_cam",
        "xgrad_cam",
    ]
    models = sorted(
        {row["model"] for row in rows},
        key=lambda model: (
            model_order.index(model.lower())
            if model.lower() in model_order
            else len(model_order),
            model,
        ),
    )
    explainers = sorted(
        {row["explain_method"] for row in rows},
        key=lambda method: (
            explainer_order.index(method)
            if method in explainer_order
            else len(explainer_order),
            method,
        ),
    )
    approaches = sorted(
        {row["approach"] for row in rows},
        key=_approach_sort_key,
    )
    lookup = {
        (row["model"], row["explain_method"], row["approach"]): row
        for row in rows
    }
    metrics = [
        ("coverage", r"Coverage $\uparrow$"),
        ("qd_score", r"QD Score $\uparrow$"),
        ("spearman", r"Spearman $\downarrow$"),
        ("quality", r"Quality $\uparrow$"),
        ("jaccard_similarity", r"Jaccard $\downarrow$"),
        ("confidence", r"Confidence"),
        ("salient_overlap", r"Overlap"),
        ("dispersion", r"Dispersion"),
    ]

    column_spec = "ll|" + "|".join("c" * len(metrics) for _ in models)
    model_spans = []
    metric_headers = []
    model_spans.append(r"\multirow{2}{*}{Explain}")
    model_spans.append(r"\multirow{2}{*}{Algorithm}")
    for model_index, model in enumerate(models):
        suffix = "|" if model_index < len(models) - 1 else ""
        model_spans.append(
            rf"\multicolumn{{{len(metrics)}}}{{c{suffix}}}{{{_model_label(model)}}}"
        )
        metric_headers.extend(label for _, label in metrics)

    lines = [
        "\\begin{table*}[t]",
        "\\centering",
        "\\caption{Comparison of explanation methods across CNN models. Values"
        " are calculated per seed first, then equally averaged across seeds;"
        " the sample standard deviation across seeds is shown as a lower-right"
        " subscript.}",
        "\\label{tab:qd_comparison}",
        "\\textit{CNN models}\\\\[0.1cm]",
        "\\resizebox{\\textwidth}{!}{%",
        f"\\begin{{tabular}}{{{column_spec}}}",
        "\\toprule",
        " & ".join(model_spans) + r" \\",
    ]
    lines += [
        *[
            rf"\cmidrule(lr){{{3 + index * len(metrics)}-"
            rf"{2 + (index + 1) * len(metrics)}}}"
            for index in range(len(models))
        ],
        "& & " + " & ".join(metric_headers) + r" \\",
        "\\midrule",
    ]

    for explainer_index, explain_method in enumerate(explainers):
        for approach_index, approach in enumerate(approaches):
            explain_cell = (
                rf"\multirow{{{len(approaches)}}}{{*}}{{"
                rf"{_explainer_label(explain_method)}}}"
                if approach_index == 0
                else ""
            )
            cells = [explain_cell, _method_label(approach)]
            for model in models:
                row = lookup.get((model, explain_method, approach))
                cells.extend(
                    _fmt_sub(row, metric) if row is not None else "--"
                    for metric, _ in metrics
                )
            lines.append(" & ".join(cells) + r" \\")
        if explainer_index < len(explainers) - 1:
            lines.append("\\midrule")

    lines += [
        "\\bottomrule",
        "\\end{tabular}",
        "}",
        "\\end{table*}",
        "",
    ]
    output_path.write_text("\n".join(lines), encoding="utf-8")


def write_csv(rows, output_path):
    fields = sorted({key for row in rows for key in row})
    front = ["model", "explain_method", "approach", "images"]
    fields = front + [field for field in fields if field not in front]
    with open(output_path, "w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=fields)
        writer.writeheader()
        writer.writerows(rows)


def main():
    args = parse_args()
    records = collect_records(args.results_root)
    if not records:
        raise SystemExit("No summary.json records found under the given roots")
    records = filter_records(records, args.models, args.seeds)
    if not records:
        filters = []
        if args.models:
            filters.append(f"models={','.join(args.models)}")
        if args.seeds:
            filters.append(f"seeds={','.join(map(str, args.seeds))}")
        raise SystemExit(f"No records matched the selected filters: {'; '.join(filters)}")
    rows = aggregate(records)

    args.output_dir.mkdir(parents=True, exist_ok=True)
    json_path = args.output_dir / "evaluation_summary.json"
    csv_path = args.output_dir / "evaluation_summary.csv"
    tex_path = args.output_dir / "comparison_table.tex"
    with open(json_path, "w", encoding="utf-8") as handle:
        json.dump(
            {"per_run": records, "aggregated": rows}, handle, indent=2,
            ensure_ascii=False,
        )
    write_csv(rows, csv_path)
    write_latex(rows, tex_path, args.baseline, args.ours)

    print(f"runs_collected: {len(records)}")
    print(f"groups: {len(rows)}")
    print(f"saved_json: {json_path}")
    print(f"saved_csv: {csv_path}")
    print(f"saved_latex: {tex_path}")


if __name__ == "__main__":
    main()
