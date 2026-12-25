"""I3D FVD in the StyleGAN-V / VideoGPT convention.

Detector: StyleGAN-V i3d_torchscript.pt (Kinetics-400 InceptionI3d ported from the
TF-Hub model used by the original FVD paper), md5 8d45542982dc92282a73cb852e3c53d4,
source https://www.dropbox.com/s/ge9e5ujwgetktms/i3d_torchscript.pt?dl=1
Path: $I3D_PATH, default <cache>/fvd/i3d_torchscript.pt.
Called exactly as StyleGAN-V does: x = uint8 video as float [0,255], shape (B,3,T,H,W),
detector(x, rescale=True, resize=True, return_features=True)
 -> rescale to [-1,1], bilinear resize each frame to 224x224 (no aspect crop),
    400-d pre-softmax logits averaged over time.
Fréchet distance: float64 mean/cov (np.cov, unbiased), scipy.linalg.sqrtm, real part
(identical to StyleGAN-V metrics/frechet_video_distance.py).

Feature modes:
  w16   16 consecutive frames, non-overlapping windows starting at frame 1:
        [1-16],[17-32],[33-48],[49-64],[65-80]; only windows fully inside
        valid_frames are used; all windows of all clips pooled (5 per clip at 81 frames).
        This is the standard FVD_16 clip length.
  full  all valid frames of the clip in one pass (81 frames), 1 feature per clip.
"""
import os

import numpy as np

WIN = 16
WIN_STARTS = [1 + WIN * i for i in range(5)]   # 1,17,33,49,65
_M = None


def model(device="cuda"):
    global _M
    if _M is None:
        import torch
        path = os.environ.get("I3D_PATH") or os.path.join(os.environ.get("EGO_EVAL_CACHE", "."), "fvd", "i3d_torchscript.pt")
        _M = torch.jit.load(path, map_location=device).eval()
    return _M


def windows_for(n):
    return [s for s in WIN_STARTS if s + WIN <= n]


def feats_video(frames, device="cuda"):
    """frames uint8 (T,H,W,3), T>=81 not required. -> dict mode -> (k,400) float64
    w16: one row per start in WIN_STARTS that fits len(frames) (order = WIN_STARTS)."""
    import torch
    m = model(device)
    x = torch.from_numpy(frames).to(device).permute(3, 0, 1, 2).float().contiguous()  # (3,T,H,W)
    out = {}
    with torch.no_grad():
        starts = windows_for(len(frames))
        if starts:
            clips = torch.stack([x[:, s:s + WIN] for s in starts]).contiguous()
            out["w16"] = m(clips, rescale=True, resize=True, return_features=True).double().cpu().numpy()
        else:
            out["w16"] = np.zeros((0, 400))
        out["full"] = m(x[None], rescale=True, resize=True, return_features=True).double().cpu().numpy()
    return out


def frechet(f1, f2):
    """||mu1-mu2||^2 + Tr(S1 + S2 - 2 sqrtm(S1 S2)).  Tr sqrtm(S1 S2) is computed as the sum of
    sqrt of the (real, clipped >= 0) eigenvalues of S1 S2 -- equal to StyleGAN-V's
    np.real(trace(scipy.linalg.sqrtm(S1 S2))) up to float error (checked by frechet_sqrtm),
    and ~20x faster, which the bootstrap needs."""
    mu1, mu2 = f1.mean(0), f2.mean(0)
    s1, s2 = np.cov(f1, rowvar=False), np.cov(f2, rowvar=False)
    ev = np.linalg.eigvals(s1 @ s2)
    tr_sqrt = np.sqrt(np.clip(ev.real, 0, None)).sum()
    return float(np.square(mu1 - mu2).sum() + np.trace(s1) + np.trace(s2) - 2 * tr_sqrt)


def frechet_sqrtm(f1, f2):
    """Reference implementation (StyleGAN-V metrics/frechet_video_distance.py)."""
    import scipy.linalg
    mu1, mu2 = f1.mean(0), f2.mean(0)
    s1, s2 = np.cov(f1, rowvar=False), np.cov(f2, rowvar=False)
    s = scipy.linalg.sqrtm(np.dot(s1, s2))
    return float(np.real(np.square(mu1 - mu2).sum() + np.trace(s1 + s2 - s * 2)))
