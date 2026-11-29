from __future__ import annotations

import argparse
import importlib
import json
import sys
from pathlib import Path

import numpy as np
from PIL import Image
from tqdm import tqdm


def load_function(spec: str):
    if ":" not in spec:
        raise ValueError("--predictor must use module:function format")
    module_name, function_name = spec.split(":", 1)
    module = importlib.import_module(module_name)
    fn = getattr(module, function_name, None)
    if not callable(fn):
        raise AttributeError(f"Predictor is not callable: {spec}")
    return fn


def select_datasets(bench_root: Path, requested: str) -> list[str]:
    datasets = sorted(p.name for p in bench_root.iterdir() if p.is_dir())
    if requested.strip():
        selected = [x.strip() for x in requested.split(",") if x.strip()]
        datasets = [d for d in datasets if d in selected]
    if not datasets:
        raise ValueError("No benchmark datasets selected.")
    return datasets


def to_uint8_image(pred: np.ndarray) -> Image.Image:
    arr = np.asarray(pred, dtype=np.float32)
    if arr.ndim not in (2, 3):
        raise ValueError(f"Predictor must return HxW or HxWxC, got {arr.shape}")
    if arr.ndim == 3 and arr.shape[2] not in (1, 3):
        raise ValueError(f"Predictor must return 1 or 3 channels, got {arr.shape}")
    if arr.ndim == 3 and arr.shape[2] == 1:
        arr = arr[..., 0]
    arr = np.clip(arr, 0.0, 1.0)
    return Image.fromarray((arr * 255.0).round().astype(np.uint8))


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Generate external-method predictions in benchmark pred-folder layout."
    )
    parser.add_argument("--bench-root", required=True)
    parser.add_argument("--out-root", required=True)
    parser.add_argument("--code-root", required=True)
    parser.add_argument("--predictor", required=True, help="module:function")
    parser.add_argument("--datasets", default="")
    parser.add_argument("--sigmas", default="25")
    parser.add_argument("--overwrite", action="store_true")
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    sys.path.insert(0, str(Path(args.code_root).resolve()))

    from benchmark_awgn_methods import build_rel_to_path_map, load_img, parse_sigmas

    predict = load_function(args.predictor)
    bench_root = Path(args.bench_root)
    out_root = Path(args.out_root)
    out_root.mkdir(parents=True, exist_ok=True)

    datasets = select_datasets(bench_root, args.datasets)
    sigmas = parse_sigmas(args.sigmas)

    summary = {
        "bench_root": str(bench_root),
        "out_root": str(out_root),
        "predictor": args.predictor,
        "datasets": datasets,
        "sigmas": sigmas,
        "runs": [],
    }

    for dataset in datasets:
        for sigma in sigmas:
            clean_root = bench_root / dataset / f"sigma{sigma}" / "clean"
            noisy_root = bench_root / dataset / f"sigma{sigma}" / "noisy"
            if not clean_root.exists() or not noisy_root.exists():
                raise FileNotFoundError(
                    f"Missing benchmark folders for {dataset}, sigma={sigma}"
                )

            clean_map = build_rel_to_path_map(clean_root)
            noisy_map = build_rel_to_path_map(noisy_root)
            keys = sorted(set(clean_map).intersection(noisy_map))
            if not keys:
                raise RuntimeError(
                    f"No matched clean/noisy files for {dataset}, sigma={sigma}"
                )

            pred_root = out_root / dataset / f"sigma{sigma}"
            written = 0
            skipped = 0

            for key in tqdm(keys, desc=f"{args.predictor} {dataset} sigma={sigma}", ncols=120):
                target = pred_root / key
                if target.exists() and not args.overwrite:
                    skipped += 1
                    continue

                noisy = load_img(noisy_map[key])
                noisy_hwc = noisy.permute(1, 2, 0).cpu().numpy()
                pred = predict(noisy_hwc, float(sigma))
                pred_img = to_uint8_image(pred)

                target.parent.mkdir(parents=True, exist_ok=True)
                pred_img.save(target)
                written += 1

            summary["runs"].append(
                {
                    "dataset": dataset,
                    "sigma": sigma,
                    "written": written,
                    "skipped": skipped,
                }
            )

    manifest = out_root / "external_prediction_manifest.json"
    manifest.write_text(json.dumps(summary, indent=2), encoding="utf-8")
    print(json.dumps(summary, indent=2))
    print(f"Saved manifest to: {manifest}")


if __name__ == "__main__":
    main()
