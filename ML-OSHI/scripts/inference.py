"""Image / folder / video inference for UAVDT YOLO11s weights."""

from __future__ import annotations

import argparse
from pathlib import Path

from ultralytics import YOLO


def main() -> None:
    root = Path(__file__).resolve().parents[1]
    parser = argparse.ArgumentParser(description="YOLO inference (image/folder/video)")
    parser.add_argument("source", help="Path to image, folder, or video")
    parser.add_argument(
        "--weights",
        default=str(root / "runs" / "detect" / "uavdt_yolo11s" / "weights" / "best.pt"),
    )
    parser.add_argument("--conf", type=float, default=0.25)
    parser.add_argument("--imgsz", type=int, default=640)
    parser.add_argument("--out", default=str(root / "runs" / "predict"))
    parser.add_argument("--name", default="uavdt")
    parser.add_argument(
        "--track",
        action="store_true",
        help="Use ByteTrack (useful for video / frame folders)",
    )
    args = parser.parse_args()

    weights = Path(args.weights)
    if not weights.exists():
        raise FileNotFoundError(f"Weights not found: {weights}")

    model = YOLO(str(weights))
    common = dict(
        source=args.source,
        conf=args.conf,
        imgsz=args.imgsz,
        save=True,
        project=args.out,
        name=args.name,
        exist_ok=True,
    )
    if args.track:
        model.track(tracker="bytetrack.yaml", persist=True, **common)
    else:
        model.predict(**common)

    print("Done. Check:", Path(args.out) / args.name)


if __name__ == "__main__":
    main()
