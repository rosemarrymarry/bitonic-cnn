from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
from PIL import Image
from tqdm import tqdm

from benchmark_awgn_methods import build_rel_to_path_map, load_img, parse_sigmas, run_bm3d


def select_datasets(bench_root: Path, requested: str) -> list[str]:
    datasets = sorted(p.name for p in bench_root.iterdir() if p.is_dir())
    if requested.strip():
        selected = [x.strip() for x in requested.split(",") if x.strip()]
        datasets = [d for d in datasets if d in selected]
    if not datasets:
        raise ValueError("No benchmark datasets selected.")
    return datasets


def to_uint8_image(pred) -> Image.Image:
    arr = pred.detach().cpu().numpy()
    if arr.ndim == 3 and arr.shape[0] == 1:
        arr = arr[0]
    elif arr.ndim == 3:
        arr = np.transpose(arr, (1, 2, 0))
    arr = np.clip(arr, 0.0, 1.0)
    arr = (arr * 255.0).round().astype(np.uint8)
    return Image.fromarray(arr)


def cache_dataset(
    bench_root: Path,
    out_root: Path,
    dataset: str,
    sigma: int,
    overwrite: bool,
) -> tuple[int, int]:
    clean_root = bench_root / dataset / f"sigma{sigma}" / "clean"
    noisy_root = bench_root / dataset / f"sigma{sigma}" / "noisy"
    if not clean_root.exists() or not noisy_root.exists():
        raise FileNotFoundError(f"Missing benchmark folders for {dataset}, sigma={sigma}")

    clean_map = build_rel_to_path_map(clean_root)
    noisy_map = build_rel_to_path_map(noisy_root)
    keys = sorted(set(clean_map).intersection(noisy_map))
    if not keys:
        raise RuntimeError(f"No matched clean/noisy files for {dataset}, sigma={sigma}")

    pred_root = out_root / dataset / f"sigma{sigma}"
    written = 0
    skipped = 0

    for key in tqdm(keys, desc=f"BM3D {dataset} sigma={sigma}", ncols=120):
        target = pred_root / key
        if target.exists() and not overwrite:
            skipped += 1
            continue

        noisy = load_img(noisy_map[key])
        pred = run_bm3d(noisy, sigma=sigma)
        pred_img = to_uint8_image(pred)

        target.parent.mkdir(parents=True, exist_ok=True)
        pred_img.save(target)
        written += 1

    return written, skipped


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Precompute channel-wise BM3D predictions in benchmark prediction-folder layout."
    )
    parser.add_argument("--bench-root", type=str, required=True)
    parser.add_argument("--out-root", type=str, required=True)
    parser.add_argument("--datasets", type=str, default="")
    parser.add_argument("--sigmas", type=str, default="25")
    parser.add_argument("--overwrite", action="store_true")
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    bench_root = Path(args.bench_root)
    out_root = Path(args.out_root)
    out_root.mkdir(parents=True, exist_ok=True)

    datasets = select_datasets(bench_root, args.datasets)
    sigmas = parse_sigmas(args.sigmas)

    summary: dict[str, object] = {
        "method": "BM3D_channelwise",
        "bench_root": str(bench_root),
        "out_root": str(out_root),
        "datasets": datasets,
        "sigmas": sigmas,
        "runs": [],
    }

    for dataset in datasets:
        for sigma in sigmas:
            written, skipped = cache_dataset(
                bench_root=bench_root,
                out_root=out_root,
                dataset=dataset,
                sigma=sigma,
                overwrite=args.overwrite,
            )
            summary["runs"].append(
                {
                    "dataset": dataset,
                    "sigma": sigma,
                    "written": written,
                    "skipped": skipped,
                }
            )

    manifest = out_root / "bm3d_cache_manifest.json"
    manifest.write_text(json.dumps(summary, indent=2), encoding="utf-8")
    print(json.dumps(summary, indent=2))
    print(f"Saved manifest to: {manifest}")


if __name__ == "__main__":
    main()
