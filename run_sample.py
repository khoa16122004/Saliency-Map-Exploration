import argparse
import csv
import json
import os
import random
import sys
from pathlib import Path

import numpy as np
import torch
from PIL import Image
from torchvision.utils import save_image


ROOT_DIR = os.path.dirname(os.path.abspath(__file__))
CORE_DIR = os.path.join(ROOT_DIR, "core")
if CORE_DIR not in sys.path:
    sys.path.insert(0, CORE_DIR)

from LossFunctions import QualityDiversityFitness
from QD import OVERLAP_DESCRIPTOR_MAX, QualityDiversity
from util import get_explainable_method, get_torchvision_model
from weightedSUM_GA import Weighted_Sum_GA


EXPLAIN_METHODS = [
    "simple_gradient",
    "integrated_gradients",
    "input_gradient",
    "grad_cam",
    "xgrad_cam",
    "raw_attention",
    "attention_rollout",
    "attention_grad",
    "layer_cam",
]


def parse_args():
    parser = argparse.ArgumentParser(
        description="Compare class-preserving GA baselines and QD on images"
    )
    parser.add_argument(
        "--image",
        nargs="+",
        required=True,
        help="One or more images; useful for a small-sample comparison",
    )
    parser.add_argument("--output-root", type=Path, default=Path("sample_outputs"))
    parser.add_argument("--model", default="resnet18")
    parser.add_argument("--label", type=int, default=None)
    parser.add_argument(
        "--explain-method", default="input_gradient", choices=EXPLAIN_METHODS
    )
    parser.add_argument("--pop-size", type=int, default=20)
    parser.add_argument(
        "--eval-batch-size",
        type=int,
        default=8,
        help="Number of candidates inferred together",
    )
    parser.add_argument("--iterations", type=int, default=50)
    parser.add_argument("--eps", type=int, default=50)
    parser.add_argument("--p-size", type=float, default=1.0)
    parser.add_argument("--pc", type=float, default=0.4)
    parser.add_argument("--pm", type=float, default=0.1)
    parser.add_argument("--zero-probability", type=float, default=0.3)
    parser.add_argument(
        "--ga-lambdas",
        default="0.25,0.5,0.75",
        help="Comma-separated Jaccard weights for independent GA baselines",
    )
    parser.add_argument(
        "--qd-grid",
        default="10,10",
        help="Salient-overlap x confidence MAP-Elites grid",
    )
    parser.add_argument("--operator-strategy", choices=["uniform"], default="uniform")
    parser.add_argument(
        "--saliency-temperature",
        type=float,
        default=1.0,
        help="Kept for CLI compatibility; operators are uniform for fair comparison",
    )
    parser.add_argument("--device", choices=["cuda", "cpu"], default="cuda")
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument(
        "--verbose",
        action="store_true",
        help="Print per-candidate scores every generation",
    )
    parser.add_argument(
        "--skip-qd", action="store_true", help="Run only the weighted-GA baselines"
    )
    args = parser.parse_args()

    args.ga_lambdas = _parse_float_list(args.ga_lambdas, "--ga-lambdas")
    args.qd_grid = _parse_int_pair(args.qd_grid, "--qd-grid")
    if not all(0.0 <= value <= 1.0 for value in args.ga_lambdas):
        parser.error("--ga-lambdas values must be in [0, 1]")
    if min(args.qd_grid) < 1:
        parser.error("--qd-grid dimensions must be positive")
    if args.eval_batch_size < 1:
        parser.error("--eval-batch-size must be positive")
    return args


def _parse_float_list(value, option):
    try:
        values = [float(item) for item in value.split(",") if item.strip()]
    except ValueError as exc:
        raise ValueError(f"{option} must be comma-separated numbers") from exc
    if not values:
        raise ValueError(f"{option} cannot be empty")
    return values


def _parse_int_pair(value, option):
    parts = value.split(",")
    if len(parts) != 2:
        raise ValueError(f"{option} expects two comma-separated integers")
    return int(parts[0]), int(parts[1])


def _set_seed(seed):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def _heatmap_tensor(saliency_map):
    map_2d = saliency_map.detach().float().cpu().squeeze()
    low, high = map_2d.min(), map_2d.max()
    if high - low > 1e-12:
        map_2d = (map_2d - low) / (high - low)
    else:
        map_2d = torch.zeros_like(map_2d)
    return map_2d


def _save_saliency_map(saliency_map, output_path):
    map_2d = _heatmap_tensor(saliency_map)
    heat = torch.stack(
        [
            torch.clamp(3.0 * map_2d, 0.0, 1.0),
            torch.clamp(3.0 * map_2d - 1.0, 0.0, 1.0),
            torch.clamp(3.0 * map_2d - 2.0, 0.0, 1.0),
        ]
    )
    save_image(heat, output_path)


def _scalar_scores(scores):
    result = {}
    for key, value in scores.items():
        if torch.is_tensor(value):
            result[key] = float(value.detach().cpu().item())
        elif isinstance(value, np.generic):
            result[key] = value.item()
        elif isinstance(value, (str, int, float, bool)) or value is None:
            result[key] = value
    return result


def _save_history(history, path):
    with open(path, "w", newline="", encoding="utf-8") as handle:
        rows = [_scalar_scores(item) for item in history]
        fields = sorted({key for row in rows for key in row})
        writer = csv.DictWriter(handle, fieldnames=fields)
        writer.writeheader()
        writer.writerows(rows)


def _save_board(clean_image, noisy_image, clean_map, elite_map, output_path):
    paths = [clean_image, noisy_image, clean_map, elite_map]
    images = [Image.open(path).convert("RGB") for path in paths]
    width, height = images[0].size
    board = Image.new("RGB", (width * 4, height))
    for index, image in enumerate(images):
        if image.size != (width, height):
            image = image.resize((width, height), Image.Resampling.BILINEAR)
        board.paste(image, (index * width, 0))
    board.save(output_path)


def _save_qd_elites(attacker, result, model, explain_fn, normalize, target, output_dir):
    output_dir.mkdir(parents=True, exist_ok=True)
    if not isinstance(attacker, QualityDiversity):
        best_by_cell = {}
        candidate_scores = [
            (candidate, _candidate_scores(candidate)) for candidate in result.elites
        ]
        for candidate, scores in candidate_scores:
            cell = _descriptor_cell(
                scores["salient_overlap"],
                scores["confidence"],
                attacker.params["qd_grid"],
            )
            incumbent = best_by_cell.get(cell)
            if incumbent is None or scores["quality"] > incumbent[2]["quality"]:
                best_by_cell[cell] = (
                    cell,
                    candidate,
                    scores,
                    getattr(candidate, "saliency_map", None),
                )
        candidates = list(best_by_cell.values())
    else:
        candidates = [
            (
                entry.cell,
                entry.candidate,
                entry.scores,
                entry.saliency_map,
            )
            for entry in attacker.archive.values()
        ]

    records = []
    for rank, (cell, candidate, saved_scores, saved_map) in enumerate(candidates):
        name = "best_elite" if cell is None else f"cell_{cell[0]}_{cell[1]}"
        cell_dir = output_dir / name
        cell_dir.mkdir(parents=True, exist_ok=True)
        image = candidate.generate_adv_image()
        if saved_map is None:
            saliency, _ = explain_fn(model, image.unsqueeze(0), normalize, target)
            saliency = saliency[0]
        else:
            saliency = saved_map
        map_path = cell_dir / "saliency_map.png"
        image_path = cell_dir / "candidate.png"
        _save_saliency_map(saliency, str(map_path))
        save_image(image.detach().cpu(), image_path)
        tensor_path = cell_dir / "saliency_map.pt"
        torch.save(saliency.detach().float().cpu(), tensor_path)
        record = {
            "rank": rank,
            "cell": list(cell) if cell is not None else None,
            "scores": _scalar_scores(saved_scores),
            "image": str(image_path),
            "map": str(map_path),
            "map_tensor": str(tensor_path),
        }
        with open(cell_dir / "metrics.json", "w", encoding="utf-8") as handle:
            json.dump(record, handle, indent=2, ensure_ascii=False)
        records.append(record)
    return records


def _descriptor_cell(salient_overlap, confidence, grid_shape):
    descriptors = (
        (salient_overlap / OVERLAP_DESCRIPTOR_MAX).clamp(0.0, 1.0),
        confidence.clamp(0.0, 1.0),
    )
    return tuple(
        min(int(float(value) * size), size - 1)
        for value, size in zip(descriptors, grid_shape)
    )


def _candidate_scores(candidate):
    return {
        "jaccard_loss": candidate.jaccard_loss,
        "jaccard_similarity": 1.0 - candidate.jaccard_loss,
        "quality": candidate.quality,
        "confidence": candidate.confidence,
        "salient_overlap": candidate.salient_overlap,
        "dispersion": candidate.dispersion,
        "predicted_label": candidate.pred_label,
        "preserves_class": not candidate.is_adversarial,
    }


def _save_qd_grid(attacker, result, output_dir):
    output_dir.mkdir(parents=True, exist_ok=True)
    grid_shape = attacker.grid_shape if isinstance(
        attacker, QualityDiversity
    ) else tuple(attacker.params["qd_grid"])
    height, width = grid_shape
    quality = torch.full((height, width), float("nan"))
    occupancy = torch.zeros((height, width), dtype=torch.int64)
    if isinstance(attacker, QualityDiversity):
        entries = attacker.archive.items()
        for cell, elite in entries:
            quality[cell[0], cell[1]] = float(elite.scores["quality"])
            occupancy[cell[0], cell[1]] = 1
    else:
        best_by_cell = {}
        candidate_scores = [
            (candidate, _candidate_scores(candidate)) for candidate in result.elites
        ]
        for candidate, scores in candidate_scores:
            cell = _descriptor_cell(
                scores["salient_overlap"],
                scores["confidence"],
                grid_shape,
            )
            if cell not in best_by_cell or scores["quality"] > best_by_cell[cell]["quality"]:
                best_by_cell[cell] = scores
        for cell, scores in best_by_cell.items():
            quality[cell[0], cell[1]] = float(scores["quality"])
            occupancy[cell[0], cell[1]] = 1

    tensor_path = output_dir / "archive_grid.pt"
    image_path = output_dir / "elite_map.png"
    csv_path = output_dir / "archive_grid.csv"
    torch.save(
        {
            "quality": quality,
            "occupancy": occupancy,
            "grid_shape": grid_shape,
            "row_descriptor": "salient_overlap",
            "column_descriptor": "confidence",
            "row_axis_range": [0.0, OVERLAP_DESCRIPTOR_MAX],
            "column_axis_range": [0.0, 1.0],
            "axes": "overlap rescaled to its axis range; values above saturate",
        },
        tensor_path,
    )
    import matplotlib.pyplot as plt
    import numpy as np

    values = quality.cpu().numpy()
    masked = np.ma.masked_invalid(values)
    if masked.count() > 0:
        vmin = float(masked.min())
        vmax = float(masked.max())
        if vmax - vmin < 1e-6:
            vmin, vmax = vmin - 1e-3, vmax + 1e-3
    else:
        vmin, vmax = 0.0, 1.0

    colormap = plt.get_cmap("hot").copy()  # higher quality = hotter color
    colormap.set_bad(color="#d0d0d0")  # empty cells show as neutral gray

    figure, axis = plt.subplots(figsize=(10, 7))
    image = axis.imshow(
        masked,
        origin="upper",
        extent=(0.0, 1.0, OVERLAP_DESCRIPTOR_MAX, 0.0),
        aspect="auto",
        cmap=colormap,
        vmin=vmin,
        vmax=vmax,
        interpolation="nearest",
    )
    axis.set_xlabel("Target-class confidence")
    axis.set_ylabel(
        f"Overlap with clean salient region (capped at {OVERLAP_DESCRIPTOR_MAX:g})"
    )
    axis.set_title(
        "QD Elite Map"
        if isinstance(attacker, QualityDiversity)
        else "GA Elite Map"
    )
    axis.set_xlim(0.0, 1.0)
    axis.set_ylim(OVERLAP_DESCRIPTOR_MAX, 0.0)
    figure.colorbar(
        image,
        ax=axis,
        label=f"Quality = 1 - Jaccard similarity (range {vmin:.3f}-{vmax:.3f})",
    )
    figure.tight_layout()
    figure.savefig(image_path, dpi=180)
    plt.close(figure)
    with open(csv_path, "w", newline="", encoding="utf-8") as handle:
        writer = csv.writer(handle)
        writer.writerow(["overlap_cell", "confidence_cell", "quality", "occupied"])
        for row in range(height):
            for column in range(width):
                value = quality[row, column]
                writer.writerow(
                    [
                        row,
                        column,
                        "" if torch.isnan(value) else float(value),
                        int(occupancy[row, column]),
                    ]
                )
    return {
        "image": str(image_path),
        "tensor": str(tensor_path),
        "csv": str(csv_path),
        "shape": [height, width],
    }


def _search_params(args, x_tensor, fitness):
    return {
        "x_tensor": x_tensor,
        "fitness": fitness,
        "pop_size": args.pop_size,
        "iterations": args.iterations,
        "eps": args.eps,
        "p_size": args.p_size,
        "pc": args.pc,
        "pm": args.pm,
        "zero_probability": args.zero_probability,
        "all_pixels": torch.arange(
            x_tensor.shape[-2] * x_tensor.shape[-1], device=x_tensor.device
        ),
        "operator_strategy": args.operator_strategy,
        "saliency_temperature": args.saliency_temperature,
        "device": args.device,
        "qd_grid": args.qd_grid,
        "verbose": getattr(args, "verbose", False),
    }


def _run_approach(
    output_dir,
    approach,
    attacker,
    fitness,
    clean_image,
    model,
    explain_fn,
    normalize,
    target,
    metadata,
):
    output_dir.mkdir(parents=True, exist_ok=True)
    result = attacker.attack()
    final_metrics = fitness.evaluate_solutions([result.candidate])
    final_scores = {
        **_scalar_scores(result.scores),
        "jaccard_loss": float(final_metrics.jaccard_loss[0].cpu()),
        "jaccard_similarity": float(final_metrics.jaccard_similarity[0].cpu()),
        "quality": float(final_metrics.quality[0].cpu()),
        "confidence": float(final_metrics.confidence[0].cpu()),
        "salient_overlap": float(final_metrics.salient_overlap[0].cpu()),
        "dispersion": float(final_metrics.dispersion[0].cpu()),
        "predicted_label": int(final_metrics.predicted_labels[0]),
        "preserves_class": bool(final_metrics.preserves_class[0]),
    }
    if isinstance(attacker, QualityDiversity):
        final_scores["qd_archive_size"] = len(attacker.archive)
        final_scores["qd_coverage"] = attacker.coverage()

    clean_image_path = output_dir / "clean.png"
    noisy_image_path = output_dir / "noisy.png"
    clean_map_path = output_dir / "clean_map.png"
    elite_map_path = output_dir / "elite_map.png"
    save_image(clean_image.detach().cpu(), clean_image_path)
    save_image(result.adv_image.detach().cpu(), noisy_image_path)
    _save_saliency_map(fitness.saliency_true[0], clean_map_path)
    _save_saliency_map(final_metrics.saliency_maps[0], elite_map_path)
    torch.save(fitness.saliency_true.detach().float().cpu(), output_dir / "clean_map.pt")
    torch.save(final_metrics.saliency_maps.detach().float().cpu(), output_dir / "elite_map.pt")
    _save_board(
        clean_image_path,
        noisy_image_path,
        clean_map_path,
        elite_map_path,
        output_dir / "comparison.png",
    )
    _save_history(result.history, output_dir / "history.csv")
    elites = _save_qd_elites(
        attacker, result, model, explain_fn, normalize, target, output_dir / "elites"
    )
    qd_grid = _save_qd_grid(
        attacker, result, output_dir / "qd_grid"
    )

    summary = {
        "approach": approach,
        **metadata,
        **final_scores,
        "l0_distance": int(result.candidate.l0_distance(result.adv_image)),
        "clean_image": str(clean_image_path),
        "noisy_image": str(noisy_image_path),
        "clean_map": str(clean_map_path),
        "elite_map": str(elite_map_path),
        "comparison": str(output_dir / "comparison.png"),
        "history": str(output_dir / "history.csv"),
        "elites": elites,
        "qd_grid": qd_grid,
    }
    with open(output_dir / "summary.json", "w", encoding="utf-8") as handle:
        json.dump(summary, handle, indent=2, ensure_ascii=False)
    return summary


def run_experiment(args):
    if args.device == "cuda" and not torch.cuda.is_available():
        args.device = "cpu"
        print("CUDA is not available, switching to CPU")
    device = torch.device(args.device)
    model, spatial, normalize = get_torchvision_model(args.model, pretrained=True)
    model = model.to(device).eval()
    explain_fn = get_explainable_method(args.explain_method)
    args.output_root.mkdir(parents=True, exist_ok=True)

    all_results = []
    for sample_index, raw_image_path in enumerate(args.image):
        image_path = Path(raw_image_path)
        if not image_path.exists():
            raise FileNotFoundError(f"Image not found: {image_path}")
        x_tensor = spatial(Image.open(image_path).convert("RGB")).unsqueeze(0).to(device)
        with torch.no_grad():
            clean_prediction = int(model(normalize(x_tensor)).argmax(dim=1).item())
        target_class = clean_prediction if args.label is None else int(args.label)
        target = torch.tensor([target_class], device=device)
        fitness = QualityDiversityFitness(
            model=model,
            x_tensor=x_tensor,
            normalize=normalize,
            y_true=target,
            explain_method=explain_fn,
            evaluation_batch_size=args.eval_batch_size,
        )
        sample_dir = args.output_root / image_path.stem
        sample_dir.mkdir(parents=True, exist_ok=True)
        metadata = {
            "image": str(image_path),
            "model": args.model,
            "explain_method": args.explain_method,
            "target_class": target_class,
            "clean_prediction": clean_prediction,
            "seed": args.seed + sample_index,
        }

        for approach_index, jaccard_weight in enumerate(args.ga_lambdas):
            seed = args.seed + sample_index * 1000 + approach_index
            _set_seed(seed)
            params = _search_params(args, x_tensor, fitness)
            params["lambda_jaccard"] = jaccard_weight
            approach = f"ga_lambda_{jaccard_weight:g}"
            summary = _run_approach(
                sample_dir / approach,
                approach,
                Weighted_Sum_GA(params),
                fitness,
                x_tensor[0],
                model,
                explain_fn,
                normalize,
                target,
                {**metadata, "seed": seed},
            )
            all_results.append(summary)
            print(
                f"[{approach}] quality={summary['quality']:.4f} "
                f"confidence={summary['confidence']:.4f} "
                f"overlap={summary['salient_overlap']:.4f} "
                f"disp={summary['dispersion']:.4f}"
            )

        if not args.skip_qd:
            seed = args.seed + sample_index * 1000 + len(args.ga_lambdas)
            _set_seed(seed)
            params = _search_params(args, x_tensor, fitness)
            summary = _run_approach(
                sample_dir / "qd",
                "qd",
                QualityDiversity(params),
                fitness,
                x_tensor[0],
                model,
                explain_fn,
                normalize,
                target,
                {**metadata, "seed": seed},
            )
            all_results.append(summary)
            print(
                f"[qd] quality={summary['quality']:.4f} "
                f"coverage={summary['qd_coverage']:.3f} "
                f"confidence={summary['confidence']:.4f}"
            )

    report = {
        "config": {
            "ga_lambdas": args.ga_lambdas,
            "qd_grid": list(args.qd_grid),
            "pop_size": args.pop_size,
            "iterations": args.iterations,
            "eps": args.eps,
            "p_size": args.p_size,
            "eval_batch_size": args.eval_batch_size,
            "model": args.model,
            "explain_method": args.explain_method,
        },
        "results": all_results,
    }
    report_path = args.output_root / "comparison_report.json"
    with open(report_path, "w", encoding="utf-8") as handle:
        json.dump(report, handle, indent=2, ensure_ascii=False)
    print(f"saved_report: {report_path}")
    return report


def main():
    run_experiment(parse_args())


if __name__ == "__main__":
    main()
