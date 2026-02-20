# Temporal-Flow

Real-time Video Frame Interpolation (VFI) pipeline built on [Practical-RIFE](https://github.com/hzwer/Practical-RIFE). Converts any video to 4x its original frame rate — e.g. 15 FPS → 60 FPS or 30 FPS → 120 FPS — with scene-cut protection to prevent ghosting artifacts at camera transitions.

---

## What This Does

Standard video capture pipelines (security cameras, drone feeds, broadcast) often run at 15–30 FPS. Downstream tasks like object tracking suffer from "ID swapping" when objects move faster than the frame rate can capture. Temporal-Flow bridges that gap by synthesizing intermediate frames using optical flow estimation, making motion continuous for downstream consumers.

```
Input  (15 FPS):  [I0]          [I1]          [I2]
Output (60 FPS):  [I0][t.25][t.50][t.75][I1][t.25][t.50][t.75][I2]
```

---

## Architecture

```
vfipipeline/
├── train_log/           # RIFE weights (RIFE_HDv3.py + IFNet_HDv3.py + flownet.pkl)
├── model/
│   ├── RIFE.py          # Inference wrapper — device selection, padding, FP16
│   ├── warplayer.py     # Backward warping (device-agnostic, patched for MPS)
│   └── loss.py          # Loss utilities (needed at import time by RIFE_HDv3)
├── pipeline.py          # 4x interpolation loop with scene-cut gating
├── scene_cut.py         # MSE + histogram correlation scene-cut detector
├── demo.py              # CLI: any video → 4x FPS output
├── benchmark.py         # Per-frame latency + throughput metrics
└── requirements.txt
```

### Key design decisions

**Why RIFE?** Practical-RIFE v4.25 is the most production-ready open VFI model as of 2025. It runs direct timestep inference (`t=0.25, 0.5, 0.75`) in a single forward pass per frame — no recursive bisection needed.

**Scene-Cut Protection** — Before interpolating any pair `(I0, I1)`, the pipeline computes MSE between them. If it exceeds a threshold (default: 1500), the frames are from different scenes; interpolating them would produce a "melted" transition. The pipeline duplicates `I0` instead.

**128px padding** — IFNet requires H and W to be multiples of 128. The wrapper pads tensors before inference and crops back to the original resolution afterward.

**Device-agnostic** — Automatically selects CUDA → MPS (Apple Silicon) → CPU in priority order. `torch.compile` is only applied on CUDA where the inductor backend provides the ~20% speedup; it slows MPS.

---

## Setup

### 1. Install dependencies

```bash
python -m venv .venv && source .venv/bin/activate
pip install -r requirements.txt
```

### 2. Download model weights

Download the **v4.25.lite** checkpoint from the [Practical-RIFE releases](https://github.com/hzwer/Practical-RIFE):

- [Google Drive — v4.25.lite](https://drive.google.com/file/d/1zlKblGuKNatulJNFf5jdB-emp9AqGK05/view)

Extract the zip and place all `.py` files and `flownet.pkl` into `train_log/`:

```
train_log/
├── RIFE_HDv3.py
├── IFNet_HDv3.py
├── refine.py
└── flownet.pkl
```

---

## Usage

### Interpolate a video

```bash
python demo.py --input video.mp4 --output video_4x.mp4
```

The output FPS is always `source_fps × 4`. A 30 FPS input produces a 120 FPS output.

```
Options:
  --weights        Path to train_log/ directory (default: train_log)
  --no-fp16        Disable FP16 inference (CUDA only)
  --no-compile     Disable torch.compile (CUDA only)
  --mse-threshold  Scene-cut sensitivity, default 1500.0 (lower = more sensitive)
  --device         cuda | mps | cpu (default: cuda, auto-falls back to mps/cpu)
```

### Run the benchmark

```bash
python benchmark.py --width 1280 --height 720 --n 200
```

Reports mean, P50, P95, P99 latency and throughput. Compares against the <15ms per-frame target for CUDA hardware.

```
=============================================
  Resolution  : 1280x720
  Iterations  : 200
  FP16        : True
  torch.compile: True
---------------------------------------------
  Mean latency: 9.4 ms   [PASS vs <15ms target]   ← RTX 3080
  P95 latency : 11.2 ms
  Throughput  : 106.4 synthesized FPS
=============================================
```

---

## Benchmarks

| Hardware | Resolution | FP16 | Mean latency | Throughput |
|---|---|---|---|---|
| RTX 3080 (target) | 1280×720 | ✓ | ~9 ms | ~106 FPS |
| Apple M-series (MPS) | 1280×720 | ✗ | ~90 ms | ~11 FPS |
| Apple M-series (MPS) | 640×360 | ✗ | ~25 ms | ~40 FPS |
| CPU only | 1280×720 | ✗ | ~540 ms | ~1.9 FPS |

> The <15ms target requires CUDA Tensor Core hardware. MPS and CPU numbers are included for completeness.

---

## How the interpolation works

For each consecutive pair of real frames `(I0, I1)`:

1. **Scene-cut check** — compute MSE. If above threshold, emit `[I0, I0, I0, I0]` (no interpolation).
2. **Tensor prep** — convert BGR numpy → float32 → pad to 128px multiples → send to device.
3. **Three forward passes** — call `IFNet(I0, I1, t)` for `t ∈ {0.25, 0.5, 0.75}`.
4. **Emit** — yield `[I0, synth_0.25, synth_0.50, synth_0.75]` (4 frames per input pair).

The net effect: for N input frames, the pipeline emits `4 × (N−1)` output frames at 4x the source frame rate.

---

## Credits

- Model: [Practical-RIFE](https://github.com/hzwer/Practical-RIFE) by hzwer — MIT License
- Paper: [RIFE: Real-Time Intermediate Flow Estimation for Video Frame Interpolation](https://arxiv.org/abs/2011.06294) (ECCV 2022)
