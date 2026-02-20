import sys
import os
import torch
import numpy as np
from torch.nn import functional as F

# Ensure project root is in sys.path so `train_log.RIFE_HDv3` resolves
_project_root = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if _project_root not in sys.path:
    sys.path.insert(0, _project_root)


def _pad_to_multiple(t: torch.Tensor, multiple: int = 128) -> tuple[torch.Tensor, tuple]:
    """Pad H and W up to the nearest multiple of `multiple`. Returns (padded, padding)."""
    _, _, h, w = t.shape
    ph = ((h - 1) // multiple + 1) * multiple
    pw = ((w - 1) // multiple + 1) * multiple
    padding = (0, pw - w, 0, ph - h)
    return F.pad(t, padding), (h, w, padding)


def _frame_to_tensor(frame: np.ndarray, device: torch.device) -> torch.Tensor:
    """BGR numpy HWC uint8 → NCHW float32 [0,1] on device."""
    # The upstream model expects RGB, but works equally with BGR since it's
    # learned from paired data — we stay consistent with BGR throughout.
    t = torch.from_numpy(frame).permute(2, 0, 1).float() / 255.0
    return t.unsqueeze(0).to(device)


def _tensor_to_frame(t: torch.Tensor, orig_h: int, orig_w: int) -> np.ndarray:
    """NCHW float32 [0,1] → HWC BGR uint8 numpy, cropped to original size."""
    arr = t.squeeze(0).float().clamp(0, 1).cpu().numpy()
    arr = (arr * 255).astype(np.uint8)
    hwc = arr.transpose(1, 2, 0)
    return hwc[:orig_h, :orig_w]


class RIFEInfer:
    """
    Inference wrapper around the upstream Practical-RIFE IFNet (v3.9+).

    Requires train_log/RIFE_HDv3.py and train_log/flownet.pkl.
    Download from: https://github.com/hzwer/Practical-RIFE (see README for links).
    """

    def __init__(
        self,
        weights_dir: str = "train_log",
        fp16: bool = True,
        use_compile: bool = True,
        scale: float = 1.0,
        device: str = "cuda",
    ):
        # Resolve best available device
        if device == "cuda" and not torch.cuda.is_available():
            if torch.backends.mps.is_available():
                device = "mps"
            else:
                device = "cpu"
        self.device = torch.device(device)
        # FP16 only makes sense on CUDA (MPS has limited fp16 op coverage)
        self.fp16 = fp16 and self.device.type == "cuda"
        self.scale = scale

        try:
            from train_log.RIFE_HDv3 import Model
        except ImportError as exc:
            raise RuntimeError(
                "Could not import RIFE model. "
                "Ensure train_log/RIFE_HDv3.py exists — it is bundled inside "
                "the checkpoint zip downloaded from the Practical-RIFE repo."
            ) from exc

        self._model = Model()
        if not hasattr(self._model, "version"):
            self._model.version = 0
        self._model.load_model(weights_dir, -1)
        self._model.eval()
        self._model.device()  # moves flownet to the device chosen in RIFE_HDv3.py

        # torch.compile only benefits CUDA (inductor backend); skip on MPS/CPU
        if use_compile and hasattr(torch, "compile") and self.device.type == "cuda":
            self._model.flownet = torch.compile(self._model.flownet)

    def infer_tensors(
        self, img0: torch.Tensor, img1: torch.Tensor, timestep: float
    ) -> tuple[torch.Tensor, int, int]:
        """
        img0, img1: [1, 3, H, W] float32 tensors on self.device.
        Returns (synthesized [1,3,H,W] float32, orig_h, orig_w).
        """
        with torch.no_grad():
            img0_p, (oh, ow, _) = _pad_to_multiple(img0)
            img1_p, _ = _pad_to_multiple(img1)
            if self.fp16:
                img0_p = img0_p.half()
                img1_p = img1_p.half()
            out = self._model.inference(img0_p, img1_p, timestep, self.scale)
            return out.float(), oh, ow

    def infer_frames(
        self, frame0: np.ndarray, frame1: np.ndarray, timestep: float
    ) -> np.ndarray:
        """Convenience wrapper: numpy BGR → numpy BGR."""
        t0 = _frame_to_tensor(frame0, self.device)
        t1 = _frame_to_tensor(frame1, self.device)
        out, oh, ow = self.infer_tensors(t0, t1, timestep)
        return _tensor_to_frame(out, oh, ow)

    def frame_to_tensor(self, frame: np.ndarray) -> torch.Tensor:
        return _frame_to_tensor(frame, self.device)

    def tensor_to_frame(self, t: torch.Tensor, orig_h: int, orig_w: int) -> np.ndarray:
        return _tensor_to_frame(t, orig_h, orig_w)
