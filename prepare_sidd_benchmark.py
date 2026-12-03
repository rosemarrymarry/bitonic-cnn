from __future__ import annotations

import argparse
import csv
import os
import shutil
from pathlib import Path

from evaluate_real_noise import RealNoisyPairDataset


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Convert matched real noisy-clean pairs into benchmark layout."
    )
    parser.add_argument("--noisy-root", required=True)
    parser.add_argument("--clean-root", required=True)
    parser.add_argument("--out-root", required=True)
    parser.add_argument("--dataset-name", default="SIDD")
    parser.add_argument("--sigma", type=float, default=25.0)
    parser.add_argument("--link-mode", choices=["symlink", "copy"], default="symlink")
    parser.add_argument("--open-max-samples", type=int, default=0)
    return parser.parse_args()


def link_or_copy(src: Path, dst: Path, mode: str) -> None:
    dst.parent.mkdir(parents=True, exist_ok=True)
    if dst.exists():
        return
    if mode == "symlink":
        try:
            os.symlink(src.resolve(), dst)
            return
        except OSError as exc:
            print(f"symlink failed for {src}: {exc}; falling back to copy")
    shutil.copy2(src, dst)


def main() -> None:
    args = parse_args()
    dataset = RealNoisyPairDataset(
        noisy_root=args.noisy_root,
        clean_root=args.clean_root,
        sigma=args.sigma,
        max_samples=args.open_max_samples or None,
        max_side=0,
    )

    base = Path(args.out_root) / args.dataset_name / f"sigma{int(args.sigma)}"
    clean_out = base / "clean"
    noisy_out = base / "noisy"
    clean_out.mkdir(parents=True, exist_ok=True)
    noisy_out.mkdir(parents=True, exist_ok=True)

    manifest = Path(args.out_root) / f"{args.dataset_name}_pair_manifest.csv"
    manifest.parent.mkdir(parents=True, exist_ok=True)

    with manifest.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(
            handle,
            fieldnames=["index", "canonical_name", "noisy_path", "clean_path"],
        )
        writer.writeheader()

        for index, (noisy_src, clean_src) in enumerate(dataset.pairs, start=1):
            canonical = f"{index:06d}.png"
            noisy_dst = noisy_out / canonical
            clean_dst = clean_out / canonical
            link_or_copy(noisy_src, noisy_dst, args.link_mode)
            link_or_copy(clean_src, clean_dst, args.link_mode)
            writer.writerow(
                {
                    "index": index,
                    "canonical_name": canonical,
                    "noisy_path": str(noisy_src),
                    "clean_path": str(clean_src),
                }
            )

    print(f"Matched pairs: {len(dataset)}")
    print(f"Benchmark root: {base}")
    print(f"Manifest: {manifest}")


if __name__ == "__main__":
    main()
