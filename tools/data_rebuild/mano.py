"""21 hand joints from MANO parameters, computed from the official MANO files with numpy only."""
import os
import pickle

import numpy as np

TIPS = [744, 320, 443, 554, 671]  # fingertip vertices, thumb to pinky
ORDER = [0, 13, 14, 15, 16, 1, 2, 3, 17, 4, 5, 6, 18, 10, 11, 12, 19, 7, 8, 9, 20]  # to the 21-keypoint order


class _Array:
    """Stand-in for the chumpy arrays inside the MANO pickles, so that chumpy is not needed."""

    def __init__(self, *a, **k):
        pass

    def __setstate__(self, s):
        self.s = s

    def numpy(self):
        if "x" in self.s:
            return np.asarray(self.s["x"])
        a = self.s["a"]
        a = a.numpy() if isinstance(a, _Array) else np.asarray(a)
        return a.ravel()[self.s["idxs"]].reshape(self.s["preferred_shape"])


class _Unpickler(pickle.Unpickler):
    def find_class(self, module, name):
        return _Array if module.startswith("chumpy") else super().find_class(module, name)


def load_mano(mano_dir, side):
    with open(os.path.join(mano_dir, f"MANO_{side.upper()}.pkl"), "rb") as f:
        d = _Unpickler(f, encoding="latin1").load()
    arr = lambda v: v.numpy() if isinstance(v, _Array) else (v.toarray() if hasattr(v, "toarray") else np.asarray(v))
    m = {k: arr(d[k]).astype(np.float64) for k in ("v_template", "shapedirs", "posedirs", "J_regressor", "weights")}
    if side == "left":  # the x components of the left-hand shape basis have the wrong sign in the released MANO file
        m["shapedirs"] = m["shapedirs"] * np.array([-1.0, 1.0, 1.0])[None, :, None]
    m["parents"] = arr(d["kintree_table"])[0].astype(np.int64)
    return m


def rodrigues(r):
    """(..., 3) axis-angle -> (..., 3, 3)"""
    a = np.linalg.norm(r + 1e-8, axis=-1, keepdims=True)
    x, y, z = np.moveaxis(r / a, -1, 0)
    o = np.zeros_like(x)
    K = np.stack([o, -z, y, z, o, -x, -y, x, o], -1).reshape(r.shape[:-1] + (3, 3))
    a = a[..., None]
    return np.eye(3) + np.sin(a) * K + (1 - np.cos(a)) * (K @ K)


def hand_joints(m, hand_pose, betas, rot, trans):
    """(N,45), (N,10), (N,3), (N,3) -> (N,21,3) joints in the camera frame, in metres"""
    n = len(hand_pose)
    v = m["v_template"] + np.einsum("vck,nk->nvc", m["shapedirs"], betas)
    J = np.einsum("jv,nvc->njc", m["J_regressor"], v)
    R = rodrigues(np.concatenate([rot, hand_pose], 1).reshape(n, 16, 3))
    v = v + np.einsum("vck,nk->nvc", m["posedirs"], (R[:, 1:] - np.eye(3)).reshape(n, -1))
    G_R, G_t = np.zeros((n, 16, 3, 3)), np.zeros((n, 16, 3))
    G_R[:, 0], G_t[:, 0] = R[:, 0], J[:, 0]
    for j in range(1, 16):
        p = m["parents"][j]
        G_R[:, j] = G_R[:, p] @ R[:, j]
        G_t[:, j] = np.einsum("nij,nj->ni", G_R[:, p], J[:, j] - J[:, p]) + G_t[:, p]
    A_t = G_t - np.einsum("njab,njb->nja", G_R, J)
    w = m["weights"][TIPS]
    tips = np.einsum("tj,njab,ntb->nta", w, G_R, v[:, TIPS]) + np.einsum("tj,nja->nta", w, A_t)
    return np.concatenate([G_t, tips], 1)[:, ORDER] + trans[:, None]
