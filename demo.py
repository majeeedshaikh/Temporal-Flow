"""
demo.py — End-to-end 15 FPS → 60 FPS video conversion.

Usage:
    python demo.py --input video_15fps.mp4 --output video_60fps.mp4
    python demo.py --input video_15fps.mp4 --output video_60fps.mp4 --no-fp16 --no-compile
"""

import argparse
import time

import cv2
from tqdm import tqdm

from model.RIFE import RIFEInfer
from pipeline import run_pipeline


def read_frames(path: str):
    cap = cv2.VideoCapture(path)
    if not cap.isOpened():
        raise FileNotFoundError(f"Cannot open video: {path}")
    try:
        while True:
            ok, frame = cap.read()
            if not ok:
                break
            yield frame
    finally:
        cap.release()


def count_frames(path: str) -> int:
    cap = cv2.VideoCapture(path)
    n = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
    cap.release()
    return n


def main():
    parser = argparse.ArgumentParser(description="Temporal-Flow: 15→60 FPS VFI")
    parser.add_argument("--input", required=True, help="Input video path (15 FPS)")
    parser.add_argument("--output", required=True, help="Output video path (60 FPS)")
    parser.add_argument("--weights", default="train_log", help="RIFE weights directory")
    parser.add_argument("--no-fp16", action="store_true", help="Disable FP16 inference")
    parser.add_argument("--no-compile", action="store_true", help="Disable torch.compile")
    parser.add_argument("--mse-threshold", type=float, default=1500.0,
                        help="MSE threshold for scene-cut detection")
    parser.add_argument("--device", default="cuda", help="Compute device (cuda/cpu)")
    args = parser.parse_args()

    print(f"Loading RIFE model from '{args.weights}' ...")
    model = RIFEInfer(
        weights_dir=args.weights,
        fp16=not args.no_fp16,
        use_compile=not args.no_compile,
        device=args.device,
    )

    # Probe input video for dimensions, frame count, and source FPS
    cap = cv2.VideoCapture(args.input)
    w = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
    h = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
    n_in = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
    src_fps = cap.get(cv2.CAP_PROP_FPS)
    cap.release()

    out_fps = src_fps * 4
    print(f"Source: {src_fps:.2f} FPS → Output: {out_fps:.2f} FPS (4x)")

    fourcc = cv2.VideoWriter_fourcc(*"mp4v")
    writer = cv2.VideoWriter(args.output, fourcc, out_fps, (w, h))

    n_out = 0
    t_start = time.perf_counter()

    with tqdm(total=max(0, (n_in - 1) * 4), desc="Synthesizing frames", unit="fr") as pbar:
        for frame in run_pipeline(read_frames(args.input), model, args.mse_threshold):
            writer.write(frame)
            n_out += 1
            pbar.update(1)

    writer.release()
    elapsed = time.perf_counter() - t_start
    print(f"\nDone. {n_out} frames written to '{args.output}'")
    print(f"Total time : {elapsed:.2f}s  |  Throughput: {n_out / elapsed:.1f} FPS")


if __name__ == "__main__":
    main()
