import argparse
import json
import os
import sys
from pathlib import Path

import torch
from PIL import Image
from tqdm.auto import tqdm


ROOT_DIR = os.path.dirname(os.path.abspath(__file__))
CORE_DIR = os.path.join(ROOT_DIR, "core")
if CORE_DIR not in sys.path:
    sys.path.insert(0, CORE_DIR)

from QD import QualityDiversity
from LossFunctions import QualityDiversityFitness
from run_sample import (
    EXPLAIN_METHODS,
    _parse_float_list,
    _parse_int_pair,
    _run_approach,
    _search_params,
    _set_seed,
)
from util import get_explainable_method, get_torchvision_model
from weightedSUM_GA import Weighted_Sum_GA


DEFAULT_IMAGENET_VAL_ROOT = "/datastore/quanphm/datasets/ImageNet/val"
DEFAULT_REMOTE_VAL_ROOT = "/datastore/elo/quanphm/dataset/ImageNet1K/val"


def parse_args():
    parser = argparse.ArgumentParser(
        description="Batch comparison of weighted-GA baselines and MAP-Elites QD"
    )
    parser.add_argument("--selection-file", type=Path)
    parser.add_argument("--model-name")
    parser.add_argument("--num-sample", type=int)
    parser.add_argument("--imagenet-val-root", type=Path, default=Path(DEFAULT_IMAGENET_VAL_ROOT))
    parser.add_argument("--replace-from-root", default=DEFAULT_REMOTE_VAL_ROOT)
    parser.add_argument("--output-root", type=Path, default=Path("batch_outputs"))
    parser.add_argument("--replace", action="store_true")
    parser.add_argument(
        "--explain-method", default="input_gradient", choices=EXPLAIN_METHODS
    )
    parser.add_argument("--label", type=int)
    parser.add_argument("--pop-size", type=int, default=50)
    parser.add_argument("--eval-batch-size", type=int, default=8)
    parser.add_argument("--iterations", type=int, default=200)
    parser.add_argument("--eps", type=int, default=50)
    parser.add_argument("--p-size", type=float, default=1.0)
    parser.add_argument("--pc", type=float, default=0.4)
    parser.add_argument("--pm", type=float, default=0.1)
    parser.add_argument("--zero-probability", type=float, default=0.3)
    parser.add_argument("--ga-lambdas", default="0.25,0.5,0.75")
    parser.add_argument("--qd-grid", default="10,10")
    parser.add_argument("--device", choices=["cuda", "cpu"], default="cuda")
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--verbose", action="store_true")
    parser.add_argument("--skip-qd", action="store_true", help="Run GA baselines only")
    parser.add_argument("--skip-ga", action="store_true", help="Run QD only")
    args = parser.parse_args()
    args.ga_lambdas = _parse_float_list(args.ga_lambdas, "--ga-lambdas")
    args.qd_grid = _parse_int_pair(args.qd_grid, "--qd-grid")
    args.operator_strategy = "uniform"
    args.saliency_temperature = 1.0
    if args.num_sample is not None and args.num_sample < 0:
        parser.error("--num-sample must be >= 0")
    if not all(0.0 <= value <= 1.0 for value in args.ga_lambdas):
        parser.error("--ga-lambdas values must be in [0, 1]")
    if args.eval_batch_size < 1:
        parser.error("--eval-batch-size must be positive")
    if args.skip_ga and args.skip_qd:
        parser.error("--skip-ga and --skip-qd cannot both be set")
    return args


def _infer_model_name(selection_file):
    stem = selection_file.stem
    return stem[: -len("_selection")] if stem.endswith("_selection") else stem


def _resolve_image(raw_path, class_name, imagenet_root, replace_from_root):
    image = Path(raw_path)
    if image.exists():
        return image
    normalized_raw = str(raw_path).replace("\\", "/")
    old_root = replace_from_root.replace("\\", "/").rstrip("/")
    if normalized_raw.startswith(old_root + "/"):
        candidate = imagenet_root / normalized_raw[len(old_root) + 1 :]
        if candidate.exists():
            return candidate
    return imagenet_root / class_name / image.name


def _load_selection(path):
    with open(path, encoding="utf-8") as handle:
        data = json.load(handle)
    if not isinstance(data, dict):
        raise ValueError(f"Selection file must contain an object: {path}")
    return data


def run_batch(args):
    if args.device == "cuda" and not torch.cuda.is_available():
        args.device = "cpu"
    selection_file = args.selection_file
    if selection_file is None:
        if not args.model_name:
            raise ValueError("Provide --model-name or --selection-file")
        selection_file = (
            Path("model_evaluation_results") / f"{args.model_name}_selection.json"
        )
    if not selection_file.exists():
        raise FileNotFoundError(f"Selection file not found: {selection_file}")
    model_name = args.model_name or _infer_model_name(selection_file)
    selections = list(_load_selection(selection_file).items())
    if args.num_sample is not None:
        selections = selections[: args.num_sample]

    device = torch.device(args.device)
    model, spatial, normalize = get_torchvision_model(model_name, pretrained=True)
    model = model.to(device).eval()
    explain_fn = get_explainable_method(args.explain_method)
    # Results are organized per model and per explanation method so multiple
    # explainers can be aggregated side by side.
    output_root = args.output_root / model_name / args.explain_method
    output_root.mkdir(parents=True, exist_ok=True)
    run_mode = "ga" if args.skip_qd else ("qd" if args.skip_ga else "comparison")
    all_results = []

    progress = tqdm(selections, total=len(selections), unit="image")
    for sample_index, (class_name, raw_path) in enumerate(progress):
        image_path = _resolve_image(
            raw_path, class_name, args.imagenet_val_root, args.replace_from_root
        )
        sample_dir = output_root / class_name / image_path.stem
        report_path = sample_dir / f"{run_mode}_summary.json"
        if report_path.exists() and not args.replace:
            all_results.append(
                json.loads(report_path.read_text(encoding="utf-8"))
            )
            progress.set_postfix(status="skipped")
            continue
        if not image_path.exists():
            missing = {
                "status": "missing_image",
                "class": class_name,
                "image": str(image_path),
            }
            sample_dir.mkdir(parents=True, exist_ok=True)
            report_path.write_text(
                json.dumps(missing, indent=2), encoding="utf-8"
            )
            all_results.append(missing)
            progress.set_postfix(status="missing")
            continue

        try:
            x_tensor = spatial(Image.open(image_path).convert("RGB")).unsqueeze(0).to(
                device
            )
            with torch.no_grad():
                clean_prediction = int(model(normalize(x_tensor)).argmax(dim=1).item())
            target_class = clean_prediction if args.label is None else args.label
            target = torch.tensor([target_class], device=device)
            fitness = QualityDiversityFitness(
                model=model,
                x_tensor=x_tensor,
                normalize=normalize,
                y_true=target,
                explain_method=explain_fn,
                evaluation_batch_size=args.eval_batch_size,
            )
            approaches = []
            ga_lambdas = [] if args.skip_ga else args.ga_lambdas
            for approach_index, value in enumerate(ga_lambdas):
                seed = args.seed + sample_index * 1000 + approach_index
                _set_seed(seed)
                params = _search_params(args, x_tensor, fitness)
                params["lambda_jaccard"] = value
                approaches.append(
                    _run_approach(
                        sample_dir / f"ga_lambda_{value:g}",
                        f"ga_lambda_{value:g}",
                        Weighted_Sum_GA(params),
                        fitness,
                        x_tensor[0],
                        model,
                        explain_fn,
                        normalize,
                        target,
                        {
                            "image": str(image_path),
                            "model": model_name,
                            "explain_method": args.explain_method,
                            "class": class_name,
                            "target_class": target_class,
                            "clean_prediction": clean_prediction,
                            "seed": seed,
                        },
                    )
                )
            if not args.skip_qd:
                seed = args.seed + sample_index * 1000 + len(args.ga_lambdas)
                _set_seed(seed)
                approaches.append(
                    _run_approach(
                        sample_dir / "qd",
                        "qd",
                        QualityDiversity(_search_params(args, x_tensor, fitness)),
                        fitness,
                        x_tensor[0],
                        model,
                        explain_fn,
                        normalize,
                        target,
                        {
                            "image": str(image_path),
                            "model": model_name,
                            "explain_method": args.explain_method,
                            "class": class_name,
                            "target_class": target_class,
                            "clean_prediction": clean_prediction,
                            "seed": seed,
                        },
                    )
                )
            result = {
                "status": "ok",
                "class": class_name,
                "image": str(image_path),
                "results": approaches,
            }
            progress.set_postfix(status="ok")
        except Exception as exc:
            result = {
                "status": "failed",
                "class": class_name,
                "image": str(image_path),
                "error": str(exc),
            }
            progress.set_postfix(status="failed")
        report_path.parent.mkdir(parents=True, exist_ok=True)
        report_path.write_text(
            json.dumps(result, indent=2, ensure_ascii=False), encoding="utf-8"
        )
        all_results.append(result)

    report_path = output_root / f"batch_report_{run_mode}.json"
    report = {
        "selection_file": str(selection_file),
        "model": model_name,
        "explain_method": args.explain_method,
        "run_mode": run_mode,
        "num_requested": args.num_sample,
        "eval_batch_size": args.eval_batch_size,
        "results": all_results,
    }
    report_path.write_text(
        json.dumps(report, indent=2, ensure_ascii=False), encoding="utf-8"
    )
    print(f"saved_report: {report_path}")
    return report


def main():
    run_batch(parse_args())


if __name__ == "__main__":
    main()
