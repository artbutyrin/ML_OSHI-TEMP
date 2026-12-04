"""Build an annotated demo video from a UAVDT sequence folder using ByteTrack."""

from __future__ import annotations

import argparse
import shutil
from pathlib import Path

import cv2
from ultralytics import YOLO


def frames_to_video(frame_dir: Path, out_mp4: Path, fps: float = 20.0) -> None:
    images = sorted(frame_dir.glob("*.jpg")) + sorted(frame_dir.glob("*.png"))
    if not images:
        raise FileNotFoundError(f"No rendered frames in {frame_dir}")
    first = cv2.imread(str(images[0]))
    h, w = first.shape[:2]
    out_mp4.parent.mkdir(parents=True, exist_ok=True)
    writer = cv2.VideoWriter(
        str(out_mp4),
        cv2.VideoWriter_fourcc(*"mp4v"),
        fps,
        (w, h),
    )
    for p in images:
        frame = cv2.imread(str(p))
        if frame is None:
            continue
        if frame.shape[0] != h or frame.shape[1] != w:
            frame = cv2.resize(frame, (w, h))
        writer.write(frame)
    writer.release()


def main() -> None:
    root = Path(__file__).resolve().parents[1]
    parser = argparse.ArgumentParser(description="UAVDT ByteTrack demo video")
    parser.add_argument(
        "--seq",
        default="M1201",
        help="Sequence name under UAV-benchmark-M (held-out preferred)",
    )
    parser.add_argument(
        "--frames-dir",
        type=Path,
        default=root / "data" / "datasets" / "UAV-benchmark-M",
    )
    parser.add_argument(
        "--weights",
        type=Path,
        default=root / "runs" / "detect" / "uavdt_yolo11s" / "weights" / "best.pt",
    )
    parser.add_argument("--conf", type=float, default=0.25)
    parser.add_argument("--imgsz", type=int, default=640)
    parser.add_argument("--fps", type=float, default=20.0)
    parser.add_argument(
        "--out",
        type=Path,
        default=root / "assets" / "demos" / "uavdt_demo.mp4",
    )
    parser.add_argument(
        "--max-frames",
        type=int,
        default=0,
        help="Optional cap for a shorter demo (0 = all frames)",
    )
    args = parser.parse_args()

    seq_dir = Path(args.frames_dir) / args.seq
    if not seq_dir.is_dir():
        raise FileNotFoundError(f"Sequence not found: {seq_dir}")
    if not Path(args.weights).exists():
        raise FileNotFoundError(f"Weights not found: {args.weights}")

    # Optional short clip via temp folder of first N frames
    source: Path | str = seq_dir
    tmp_dir = None
    if args.max_frames and args.max_frames > 0:
        imgs = sorted(seq_dir.glob("img*.jpg"))[: args.max_frames]
        tmp_dir = root / "runs" / "demo_tmp" / args.seq
        if tmp_dir.exists():
            shutil.rmtree(tmp_dir)
        tmp_dir.mkdir(parents=True)
        for p in imgs:
            # hardlink/copy
            try:
                (tmp_dir / p.name).hardlink_to(p)
            except OSError:
                shutil.copy2(p, tmp_dir / p.name)
        source = tmp_dir

    model = YOLO(str(args.weights))
    predict_root = root / "runs" / "track"
    name = f"demo_{args.seq}"
    results = model.track(
        source=str(source),
        tracker="bytetrack.yaml",
        persist=True,
        conf=args.conf,
        imgsz=args.imgsz,
        save=True,
        project=str(predict_root),
        name=name,
        exist_ok=True,
        stream=False,
    )
    _ = results  # ultralytics saves annotated frames

    rendered = predict_root / name
    # Ultralytics may nest another folder; prefer direct jpg dump
    frame_dir = rendered
    jpgs = list(rendered.glob("*.jpg"))
    if not jpgs:
        sub = [d for d in rendered.iterdir() if d.is_dir()]
        if sub:
            frame_dir = sub[0]

    out_mp4 = Path(args.out)
    frames_to_video(frame_dir, out_mp4, fps=args.fps)
    print(f"Demo saved: {out_mp4}")
    if tmp_dir and tmp_dir.exists():
        shutil.rmtree(tmp_dir, ignore_errors=True)


if __name__ == "__main__":
    main()
