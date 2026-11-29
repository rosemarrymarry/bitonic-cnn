from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import numpy as np
import torch
from PIL import Image
from tqdm import tqdm


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Generate KAIR DnCNN/FFDNet predictions in benchmark pred-folder layout."
    )
    parser.add_argument("--bench-root", required=True)
    parser.add_argument("--out-root", required=True)
    parser.add_argument("--code-root", default="/content/drive/MyDrive/bitonic-cnn/repo")
    parser.add_argument("--kair-root", default="/content/drive/MyDrive/bitonic-cnn/external/KAIR")
    parser.add_argument("--method", choices=["dncnn", "ffdnet"], required=True)
    parser.add_argument("--checkpoint", default="")
    parser.add_argument("--datasets", default="")
    parser.add_argument("--sigmas", default="25")
    parser.add_argument("--overwrite", action="store_true")
    return parser.parse_args()


def load_state_dict(path: Path) -> dict[str, torch.Tensor]:
    if not path.exists():
        raise FileNotFoundError(f"Checkpoint not found: {path}")
    ckpt = torch.load(path, map_location="cpu")
    state = ckpt.get("model", ckpt.get("state_dict", ckpt)) if isinstance(ckpt, dict) else ckpt
    return {k.removeprefix("module."): v for k, v in state.items()}


def build_model(args: argparse.Namespace, device: torch.device):
    sys.path.insert(0, str(Path(args.kair_root).resolve()))

    if args.method == "dncnn":
        from models.network_dncnn import DnCNN
        ckpt = Path(args.checkpoint or (Path(args.kair_root) / "model_zoo" / "dncnn_color_blind.pth"))
        model = DnCNN(in_nc=3, out_nc=3, nc=64, nb=17, act_mode="BR")
    else:
        from models.network_ffdnet import FFDNet
        ckpt = Path(args.checkpoint or (Path(args.kair_root) / "model_zoo" / "ffdnet_color.pth"))
        model = FFDNet(in_nc=3, out_nc=3, nc=64, nb=15, act_mode="R")

    model.load_state_dict(load_state_dict(ckpt), strict=True)
    model.to(device).eval()
    return model, ckpt


def to_tensor(noisy: np.ndarray, device: torch.device) -> torch.Tensor:
    arr = np.asarray(noisy, dtype=np.float32)
    if arr.ndim == 2:
        arr = arr[..., None]
    if arr.shape[2] == 1:
        arr = np.repeat(arr, 3, axis=2)
    if arr.ndim != 3 or arr.shape[2] != 3:
        raise ValueError(f"Expected HxWx3 input, got {arr.shape}")
    return torch.from_numpy(arr).permute(2, 0, 1).unsqueeze(0).to(device)


def to_uint8(pred: torch.Tensor) -> Image.Image:
    arr = pred.detach().clamp(0.0, 1.0)[0].permute(1, 2, 0).cpu().numpy()
    return Image.fromarray((arr * 255.0).round().astype(np.uint8))


def main() -> None:
    args = parse_args()
    sys.path.insert(0, str(Path(args.code_root).resolve()))
    from benchmark_awgn_methods import build_rel_to_path_map, load_img, parse_sigmas

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model, ckpt = build_model(args, device)
    print(f"method={args.method} checkpoint={ckpt} device={device}")

    bench_root = Path(args.bench_root)
    out_root = Path(args.out_root)
    out_root.mkdir(parents=True, exist_ok=True)

    datasets = sorted(p.name for p in bench_root.iterdir() if p.is_dir())
    if args.datasets.strip():
        selected_order = [x.strip() for x in args.datasets.split(",") if x.strip()]
        datasets = [d for d in selected_order if (bench_root / d).is_dir()]

    sigmas = parse_sigmas(args.sigmas)
    summary = {
        "method": args.method,
        "checkpoint": str(ckpt),
        "bench_root": str(bench_root),
        "out_root": str(out_root),
        "runs": [],
    }

    for dataset in datasets:
        for sigma in sigmas:
            clean_root = bench_root / dataset / f"sigma{sigma}" / "clean"
            noisy_root = bench_root / dataset / f"sigma{sigma}" / "noisy"
            clean_map = build_rel_to_path_map(clean_root)
            noisy_map = build_rel_to_path_map(noisy_root)
            keys = sorted(set(clean_map).intersection(noisy_map))
            if not keys:
                raise RuntimeError(f"No matched files: {dataset}, sigma={sigma}")

            pred_root = out_root / dataset / f"sigma{sigma}"
            written = 0
            skipped = 0

            for key in tqdm(keys, desc=f"{args.method} {dataset} sigma={sigma}", ncols=120):
                target = pred_root / key
                if target.exists() and not args.overwrite:
                    skipped += 1
                    continue

                noisy = load_img(noisy_map[key])
                noisy_hwc = noisy.permute(1, 2, 0).cpu().numpy()
                x = to_tensor(noisy_hwc, device)

                with torch.inference_mode():
                    if args.method == "dncnn":
                        pred = model(x)
                    else:
                        sigma_map = torch.full(
                            (1, 1, 1, 1), float(sigma) / 255.0,
                            dtype=x.dtype, device=x.device,
                        )
                        pred = model(x, sigma_map)

                target.parent.mkdir(parents=True, exist_ok=True)
                to_uint8(pred).save(target)
                written += 1

            summary["runs"].append(
                {"dataset": dataset, "sigma": sigma, "written": written, "skipped": skipped}
            )

    manifest = out_root / f"{args.method}_manifest.json"
    manifest.write_text(json.dumps(summary, indent=2), encoding="utf-8")
    print(json.dumps(summary, indent=2))
    print(f"Saved manifest: {manifest}")


if __name__ == "__main__":
    main()
