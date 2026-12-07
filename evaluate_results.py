"""Aggregate batch/sample results into summary tables and LaTeX.

Input: one or more result roots (e.g. outputs/qd_comparison). Every folder
containing a summary.json is treated as one (image, approach) run. Reported
metrics follow common QD practice:

- Coverage: fraction of occupied niches in the archive grid.
- QD Score: sum of niche qualities (empty niches count as zero).
- Max Score: best quality in the grid.
- Spearman: rank correlation between the clean saliency map and the final
  candidate's map (lower = stronger attack).
- Confidence / Jaccard sim / keep-class of the final candidate.

Usage:
    python evaluate_results.py --results-root outputs/qd_comparison \
        --output-dir evaluation
"""

import argparse
import csv
import json
from collections import defaultdict
from pathlib import Path

import numpy as np
import torch
from scipy.stats import spearmanr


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
        "max_score": float(filled.max()) if occupied else 0.0,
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
    for summary_path in _find_summaries(roots):
        approach_dir = summary_path.parent
        if approach_dir.name == "elites" or approach_dir.parent.name == "elites":
            continue
        with open(summary_path, encoding="utf-8") as handle:
            summary = json.load(handle)
        if "approach" not in summary:
            continue
        record = {
            "model": summary.get("model", "unknown"),
            "explain_method": summary.get("explain_method", "unknown"),
            "approach": summary["approach"],
            "image": summary.get("image"),
            "quality": summary.get("quality"),
            "jaccard_similarity": summary.get("jaccard_similarity"),
            "confidence": summary.get("confidence"),
            "salient_overlap": summary.get("salient_overlap"),
            "dispersion": summary.get("dispersion"),
            "preserves_class": summary.get("preserves_class"),
            "l0_distance": summary.get("l0_distance"),
        }
        grid = _load_grid_metrics(approach_dir)
        if grid:
            record.update(grid)
        spearman = _load_spearman(approach_dir)
        if spearman is not None:
            record["spearman"] = spearman
        records.append(record)
    return records


AGGREGATED_METRICS = [
    "coverage",
    "qd_score",
    "max_score",
    "spearman",
    "quality",
    "jaccard_similarity",
    "confidence",
    "salient_overlap",
    "dispersion",
    "l0_distance",
]


def aggregate(records):
    groups = defaultdict(list)
    for record in records:
        key = (record["model"], record["explain_method"], record["approach"])
        groups[key].append(record)

    rows = []
    for (model, explain_method, approach), members in sorted(groups.items()):
        row = {
            "model": model,
            "explain_method": explain_method,
            "approach": approach,
            "images": len(members),
        }
        for metric in AGGREGATED_METRICS:
            values = [
                member[metric]
                for member in members
                if member.get(metric) is not None
            ]
            if values:
                row[f"{metric}_mean"] = float(np.mean(values))
                row[f"{metric}_std"] = float(np.std(values))
        keep = [member["preserves_class"] for member in members
                if member.get("preserves_class") is not None]
        if keep:
            row["keep_class_rate"] = float(np.mean(keep))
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
        return f"GA ($\\lambda$={value})"
    if approach == "qd":
        return "\\textbf{QD (ours)}"
    return approach.replace("_", " ")


def _fmt_sub(row, metric, digits=2):
    mean = row.get(f"{metric}_mean")
    std = row.get(f"{metric}_std")
    if mean is None:
        return "--"
    if std is None:
        return f"{mean:.{digits}f}"
    return f"{mean:.{digits}f}$_{{{std:.{digits}f}}}$"


def _fmt_rate(row, metric, digits=2):
    value = row.get(metric)
    return "--" if value is None else f"{value:.{digits}f}"


def write_latex(rows, output_path, baseline, ours):
    lines = [
        "\\begin{table*}[t]",
        "\\centering",
        "\\caption{Weighted-GA baselines vs.\\ QD. All values are mean"
        " with standard deviation shown as a subscript.}",
        "\\label{tab:qd_comparison}",
        "\\resizebox{\\textwidth}{!}{%",
        "\\begin{tabular}{llccccccccccc}",
        "\\toprule",
        "Methods & Explainer & Coverage $\\uparrow$ & QD Score $\\uparrow$"
        " & Max Score $\\uparrow$ & Spearman $\\downarrow$"
        " & Quality $\\uparrow$ & Jaccard $\\downarrow$"
        " & Confidence & Overlap & Dispersion & Keep class $\\uparrow$"
        " & $L_0$ $\\downarrow$ \\\\",
        "\\midrule",
    ]
    previous_group = None
    previous_model = None
    for row in rows:
        group = (row["model"], row["explain_method"])
        if previous_group is not None and group != previous_group:
            lines.append("\\midrule")
        if row["model"] != previous_model:
            lines.append(
                f"\\multicolumn{{13}}{{l}}{{\\textit{{{row['model']}}}}} \\\\"
            )
            previous_model = row["model"]
        previous_group = group
        if row["approach"] == ours:
            lines.append("\\midrule")
        explainer = row["explain_method"].replace("_", " ")
        lines.append(
            f"{_method_label(row['approach'])} & {explainer} & "
            f"{_fmt_sub(row, 'coverage')} & {_fmt_sub(row, 'qd_score')} & "
            f"{_fmt_sub(row, 'max_score')} & {_fmt_sub(row, 'spearman')} & "
            f"{_fmt_sub(row, 'quality')} & "
            f"{_fmt_sub(row, 'jaccard_similarity')} & "
            f"{_fmt_sub(row, 'confidence')} & "
            f"{_fmt_sub(row, 'salient_overlap')} & "
            f"{_fmt_sub(row, 'dispersion')} & "
            f"{_fmt_rate(row, 'keep_class_rate')} & "
            f"{_fmt_sub(row, 'l0_distance')} \\\\"
        )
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
