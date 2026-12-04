"""Convert UAVDT raw frames + DET GT into YOLO detection layout.

Reads frames/GT from data/datasets (no need to move into data/raw).
Writes YOLO images/labels under data/datasets/UAVDT_yolo.
"""

from __future__ import annotations

import argparse
import os
import random
import shutil
from collections import defaultdict
from pathlib import Path

from PIL import Image

# UAVDT DET categories in *_gt_whole.txt -> YOLO class ids
CAT_TO_YOLO = {1: 0, 2: 1, 3: 2}  # car, truck, bus


def parse_gt(gt_path: Path) -> dict[int, list[tuple[int, float, float, float, float]]]:
    """Parse *_gt_whole.txt -> frame_idx -> list of (cls, left, top, w, h).

    DET format (9 fields):
      frame, id, left, top, w, h, out-of-view, occlusion, object_category
    """
    by_frame: dict[int, list[tuple[int, float, float, float, float]]] = defaultdict(list)
    for line in gt_path.read_text(encoding="utf-8", errors="ignore").splitlines():
        parts = [p.strip() for p in line.split(",")]
        if len(parts) < 9:
            continue
        frame = int(float(parts[0]))
        left, top, w, h = map(float, parts[2:6])
        cat = int(float(parts[8]))
        if cat not in CAT_TO_YOLO:
            continue
        if w <= 0 or h <= 0:
            continue
        by_frame[frame].append((CAT_TO_YOLO[cat], left, top, w, h))
    return by_frame


def to_yolo(box: tuple[int, float, float, float, float], img_w: int, img_h: int) -> str | None:
    cls, left, top, w, h = box
    xc = (left + w / 2.0) / img_w
    yc = (top + h / 2.0) / img_h
    bw = w / img_w
    bh = h / img_h
    # Drop boxes that fall fully outside after normalization quirks
    if bw <= 0 or bh <= 0:
        return None
    xc = min(max(xc, 0.0), 1.0)
    yc = min(max(yc, 0.0), 1.0)
    bw = min(max(bw, 0.0), 1.0)
    bh = min(max(bh, 0.0), 1.0)
    return f"{cls} {xc:.6f} {yc:.6f} {bw:.6f} {bh:.6f}"


def list_sequences(frames_dir: Path) -> list[str]:
    seqs = sorted(
        p.name for p in frames_dir.iterdir() if p.is_dir() and p.name.startswith("M")
    )
    if not seqs:
        raise FileNotFoundError(f"No sequence folders found in {frames_dir}")
    return seqs


def split_sequences(
    seqs: list[str], val_seqs: int, seed: int
) -> dict[str, str]:
    """Sequence-aware split: 30 pool -> train/val, rest -> test.

    With 50 UAVDT-M sequences: 24 train / 6 val / 20 test by default.
    """
    rng = random.Random(seed)
    ordered = list(seqs)
    rng.shuffle(ordered)

    n = len(ordered)
    n_train_pool = min(30, n)
    n_val = min(val_seqs, max(0, n_train_pool - 1))
    n_train = n_train_pool - n_val

    train = ordered[:n_train]
    val = ordered[n_train:n_train + n_val]
    test = ordered[n_train + n_val :]

    mapping: dict[str, str] = {}
    for s in train:
        mapping[s] = "train"
    for s in val:
        mapping[s] = "val"
    for s in test:
        mapping[s] = "test"
    return mapping


def link_or_copy(src: Path, dst: Path, use_hardlink: bool) -> None:
    dst.parent.mkdir(parents=True, exist_ok=True)
    if dst.exists():
        dst.unlink()
    if use_hardlink:
        try:
            os.link(src, dst)
            return
        except OSError:
            pass
    shutil.copy2(src, dst)


def process_sequence(
    seq: str,
    split: str,
    frames_dir: Path,
    gt_dir: Path,
    out: Path,
    stride: int,
    use_hardlink: bool,
) -> int:
    seq_dir = frames_dir / seq
    gt_path = gt_dir / f"{seq}_gt_whole.txt"
    if not gt_path.exists():
        print(f"[warn] missing GT for {seq}: {gt_path}")
        return 0

    by_frame = parse_gt(gt_path)
    images = sorted(seq_dir.glob("img*.jpg"))
    if not images:
        print(f"[warn] no images in {seq_dir}")
        return 0

    img_dir = out / "images" / split
    lbl_dir = out / "labels" / split
    img_dir.mkdir(parents=True, exist_ok=True)
    lbl_dir.mkdir(parents=True, exist_ok=True)

    count = 0
    for img_path in images:
        # img000001.jpg -> frame index 1
        stem = img_path.stem  # img000001
        try:
            frame_idx = int(stem.replace("img", ""))
        except ValueError:
            continue
        if (frame_idx - 1) % stride != 0:
            continue

        with Image.open(img_path) as im:
            img_w, img_h = im.size

        out_stem = f"{seq}_{stem}"
        link_or_copy(img_path, img_dir / f"{out_stem}.jpg", use_hardlink)

        lines: list[str] = []
        for box in by_frame.get(frame_idx, []):
            line = to_yolo(box, img_w, img_h)
            if line:
                lines.append(line)
        (lbl_dir / f"{out_stem}.txt").write_text(
            ("\n".join(lines) + ("\n" if lines else "")),
            encoding="utf-8",
        )
        count += 1
    return count


def main() -> None:
    root = Path(__file__).resolve().parents[1]
    parser = argparse.ArgumentParser(
        description="Convert UAVDT Benchmark-M + DET GT to YOLO layout"
    )
    parser.add_argument(
        "--frames-dir",
        type=Path,
        default=root / "data" / "datasets" / "UAV-benchmark-M",
    )
    parser.add_argument(
        "--gt-dir",
        type=Path,
        default=root / "data" / "datasets" / "UAV-benchmark-MOTD_v1.0" / "GT",
    )
    parser.add_argument(
        "--out",
        type=Path,
        default=root / "data" / "datasets" / "UAVDT_yolo",
    )
    parser.add_argument("--stride", type=int, default=5, help="Keep every N-th frame")
    parser.add_argument("--val-seqs", type=int, default=6, help="Val sequences from train pool")
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument(
        "--copy",
        action="store_true",
        help="Copy images instead of hardlinking (uses more disk)",
    )
    args = parser.parse_args()

    frames_dir = args.frames_dir.resolve()
    gt_dir = args.gt_dir.resolve()
    out = args.out.resolve()

    if not frames_dir.is_dir():
        raise FileNotFoundError(f"frames-dir not found: {frames_dir}")
    if not gt_dir.is_dir():
        raise FileNotFoundError(f"gt-dir not found: {gt_dir}")

    seqs = list_sequences(frames_dir)
    split_map = split_sequences(seqs, val_seqs=args.val_seqs, seed=args.seed)

    print(f"Sequences: {len(seqs)}")
    for split_name in ("train", "val", "test"):
        names = [s for s, sp in split_map.items() if sp == split_name]
        print(f"  {split_name}: {len(names)} -> {names}")

    use_hardlink = not args.copy
    counts = {"train": 0, "val": 0, "test": 0}
    for seq, split in sorted(split_map.items()):
        n = process_sequence(
            seq=seq,
            split=split,
            frames_dir=frames_dir,
            gt_dir=gt_dir,
            out=out,
            stride=args.stride,
            use_hardlink=use_hardlink,
        )
        counts[split] += n
        print(f"[{split}] {seq}: {n} frames")

    print("\nDone.")
    print(f"Output: {out}")
    for split_name, n in counts.items():
        print(f"  {split_name}: {n} images")
    print("Point data/uavdt.yaml path at this folder (already default).")


if __name__ == "__main__":
    main()
