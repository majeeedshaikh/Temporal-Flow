from __future__ import annotations

from typing import Generator, Iterator
import numpy as np

from scene_cut import is_scene_cut
from model.RIFE import RIFEInfer

# Timesteps that produce 4x frame rate: I0 + t=0.25 + t=0.5 + t=0.75
TIMESTEPS = [0.25, 0.5, 0.75]


def interpolate_pair(
    model: RIFEInfer,
    frame0: np.ndarray,
    frame1: np.ndarray,
    mse_threshold: float = 1500.0,
) -> list[np.ndarray]:
    """
    Given two consecutive frames, return a list of 4 frames at 4x rate.

    On a scene cut, duplicates frame0 to avoid ghosting across transitions.
    """
    if is_scene_cut(frame0, frame1, mse_threshold=mse_threshold):
        return [frame0, frame0, frame0, frame0]

    h, w = frame0.shape[:2]
    t0 = model.frame_to_tensor(frame0)
    t1 = model.frame_to_tensor(frame1)

    result = [frame0]
    for t in TIMESTEPS:
        synth, oh, ow = model.infer_tensors(t0, t1, t)
        result.append(model.tensor_to_frame(synth, oh, ow))
    return result


def run_pipeline(
    frames: Iterator[np.ndarray],
    model: RIFEInfer,
    mse_threshold: float = 1500.0,
) -> Generator[np.ndarray, None, None]:
    """
    Generator: consumes a 15 FPS frame iterator, yields 60 FPS frames.

    For N input frames, yields 4*(N-1) output frames.
    """
    prev = None
    for frame in frames:
        if prev is None:
            prev = frame
            continue
        for out_frame in interpolate_pair(model, prev, frame, mse_threshold):
            yield out_frame
        prev = frame
