"""
Camera of the shot with Depth Anything 3 (ByteDance, Apache-2.0 code; DA3NESTED-GIANT-LARGE-1.1 weights).

Tested against real solves (Nuke CameraTracker, 3DEqualizer) on three shots: the "ray pose" head at
756 px was the most reliable of DA3, VGGT-Omega and ViPE (about 0.5 deg mean rotation error on live
plates). Good enough for a layout camera and a world P; a final camera still comes from a real solve.

One pass over the whole shot: long shots are seen through evenly spread keyframes (at most
`max_frames`), the frames in between get an interpolated camera (rotation slerp, linear translation).
"""

import os

import numpy as np

from .. import config

MODEL = "depth-anything/DA3NESTED-GIANT-LARGE-1.1"
F = np.diag([1.0, -1.0, -1.0])                  # OpenCV camera axes -> Nuke / OpenGL axes


def cache_dir():
    """with the other models, not ~/.cache on C: (the one camtest downloaded is reused)"""
    repo = "models--" + MODEL.replace("/", "--")
    for root in config.PATHS["model_dirs"]:
        for sub in (("da3", "hf"), ("camtest", "hf")):
            d = os.path.join(root, *sub)
            if os.path.isdir(os.path.join(d, repo)):
                return d
    return config.default_download_dir(os.path.join("da3", "hf"))


def is_downloaded():
    d = cache_dir()
    return os.path.isdir(os.path.join(d, "models--" + MODEL.replace("/", "--")))


def download(log=print):
    from huggingface_hub import snapshot_download
    log("Depth Anything 3: %s" % MODEL)
    snapshot_download(repo_id=MODEL, cache_dir=cache_dir())


def keyframes(n, max_frames):
    if n <= max_frames:
        return list(range(n))
    return sorted(set(int(round(k)) for k in np.linspace(0, n - 1, max_frames)))


def run(paths, res=756, ray_pose=True, max_frames=150, log=print, check=lambda: None):
    """paths: the plate frames (8-bit display PNGs) -> dict with, for EVERY frame:
    c2w (N,4,4) OpenCV camera-to-world, fx/fy/cx/cy normalized by the image width/height (N,),
    and for the keyframes: kf (indices), depth (K,h,w) in DA3 units, conf (K,h,w) or None."""
    import torch
    from . import vendor
    vendor.install("DA3", log)
    vendor.use("DA3")
    from depth_anything_3.api import DepthAnything3
    kf = keyframes(len(paths), max_frames)
    log("[camera] Depth Anything 3 on %d of %d frames, %d px, %s"
        % (len(kf), len(paths), res, "ray pose" if ray_pose else "camera head"))
    check()
    model = DepthAnything3.from_pretrained(MODEL, cache_dir=cache_dir()).to(device=torch.device("cuda"))
    try:
        check()
        p = model.inference([paths[i] for i in kf], process_res=res, use_ray_pose=ray_pose)
    finally:
        del model
        torch.cuda.empty_cache()
    ext = np.asarray(p.extrinsics, np.float64)
    w2c = np.tile(np.eye(4), (len(ext), 1, 1))
    w2c[:, :ext.shape[1], :] = ext[:, :4, :4] if ext.shape[1] == 4 else ext
    c2w_k = np.linalg.inv(w2c)
    K = np.asarray(p.intrinsics, np.float64)
    depth = np.asarray(p.depth, np.float32)
    h, w = depth.shape[1:3]
    fx_k, fy_k = K[:, 0, 0] / w, K[:, 1, 1] / h
    cx_k, cy_k = K[:, 0, 2] / w, K[:, 1, 2] / h
    n = len(paths)
    c2w = interpolate(kf, c2w_k, n)
    lerp = lambda v: np.interp(np.arange(n), kf, v)
    return dict(c2w=c2w, fx=lerp(fx_k), fy=lerp(fy_k), cx=lerp(cx_k), cy=lerp(cy_k), kf=np.array(kf),
                depth=depth, conf=None if p.conf is None else np.asarray(p.conf, np.float32))


def interpolate(kf, c2w_k, n):
    """cameras of the keyframes -> one per frame"""
    if len(kf) == n:
        return c2w_k
    from scipy.spatial.transform import Rotation, Slerp
    t = np.arange(n)
    rot = Slerp(kf, Rotation.from_matrix(c2w_k[:, :3, :3]))(t).as_matrix()
    out = np.tile(np.eye(4), (n, 1, 1))
    out[:, :3, :3] = rot
    for k in range(3):
        out[:, k, 3] = np.interp(t, kf, c2w_k[:, k, 3])
    return out


def to_nuke(c2w_cv):
    """OpenCV camera-to-world -> Nuke (y up, camera looks down -z)"""
    out = np.array(c2w_cv, dtype=np.float64).copy()
    out[:, :3, :3] = F @ out[:, :3, :3] @ F
    out[:, :3, 3] = out[:, :3, 3] @ F
    return out


def zxy_from(R):
    """Nuke rot_order ZXY: R = Ry . Rx . Rz -> (rx, ry, rz) in degrees"""
    x = np.arcsin(np.clip(-R[1, 2], -1, 1))
    y = np.arctan2(R[0, 2], R[2, 2])
    z = np.arctan2(R[1, 0], R[1, 1])
    return np.degrees([x, y, z])


def _curve(first, values):
    return "{curve x%d %s}" % (first, " ".join("%.6g" % v for v in values))


def nuke_camera(name, first, c2w_nk, focal_mm, haperture, vaperture, xpos=0, ypos=0):
    """an animated Camera3 node, as text to paste in a .nk"""
    eul = np.array([zxy_from(M[:3, :3]) for M in c2w_nk])
    eul = np.degrees(np.unwrap(np.radians(eul), axis=0))
    t = c2w_nk[:, :3, 3]
    return ("Camera3 {\n inputs 0\n rot_order ZXY\n"
            " translate {%s %s %s}\n rotate {%s %s %s}\n focal %s\n haperture %.6g\n vaperture %.6g\n"
            " name %s\n label \"Depth Anything 3\\nlayout camera\"\n xpos %d\n ypos %d\n}\n"
            % (tuple(_curve(first, t[:, k]) for k in range(3)) + tuple(_curve(first, eul[:, k]) for k in range(3))
               + ("{%s}" % _curve(first, focal_mm), haperture, vaperture, name, xpos, ypos)))


def write_ply(path, pts, cols):
    """binary PLY: float xyz + uchar rgb"""
    rec = np.zeros(len(pts), dtype=[("x", "<f4"), ("y", "<f4"), ("z", "<f4"), ("r", "u1"), ("g", "u1"), ("b", "u1")])
    rec["x"], rec["y"], rec["z"] = pts[:, 0], pts[:, 1], pts[:, 2]
    rec["r"], rec["g"], rec["b"] = cols[:, 0], cols[:, 1], cols[:, 2]
    with open(path, "wb") as f:
        f.write(("ply\nformat binary_little_endian 1.0\nelement vertex %d\nproperty float x\nproperty float y\n"
                 "property float z\nproperty uchar red\nproperty uchar green\nproperty uchar blue\nend_header\n"
                 % len(pts)).encode())
        f.write(rec.tobytes())
