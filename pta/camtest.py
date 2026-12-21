"""Camera test: which video model gives a camera closest to a Nuke CameraTracker solve?

    camtest.bat --model vggt_omega --frames "C:\\plates\\shot.####.png" --first 1050 --last 1150 --nk track.nk
    camtest.bat --model da3 ...
    camtest.bat --model vipe --vipe-results C:\\vipe_results ...   (ViPE runs on its own: github.com/nv-tlabs/vipe)

For each model it writes, next to the .nk (or in --out):
    <model>_camera.nk   a Camera3 with the model's animation, put in the world of your Nuke camera
                        (same orientation and scale), so both cameras overlay in the 3D viewer.
                        Paste it into your script.
    <model>_P.####.exr  the plate's format, only a P layer (world position, same world): with your plate,
                        PositionToPoints turns a frame into a point cloud.
    <model>_points.ply  a light cloud of the whole shot (Houdini, Blender...).
    <model>_report.txt  rotation error against your track (frame by frame), focal, path.
and camtest_compare.png once two models or more have run.

The comparison does not depend on how each world is oriented: it compares the rotation of every
frame relative to the first one (pan, tilt, roll), which is what a camera tracker is judged on.
"""

import argparse
import glob
import json
import math
import os
import re
import sys

import numpy as np

from . import config

MODELS = ("vggt_omega", "da3", "vipe")
NAMES = {"vggt_omega": "VGGT-Omega", "da3": "Depth Anything 3", "vipe": "ViPE"}


def nice(key):
    m = key.split("_")[0] if not key.startswith("vggt_omega") else "vggt_omega"
    rest = key[len(m):].strip("_")
    return NAMES.get(m, m) + (" (%s)" % rest if rest else "")
F = np.diag([1.0, -1.0, -1.0])        # OpenCV (x right, y down, z forward) <-> Nuke (y up, looks down -Z)


# ---------------------------------------------------------------- Nuke camera in / out

def _curve(text):
    """'{curve x1050 a b c}' or '12.5' -> {frame: value}"""
    text = text.strip()
    m = re.search(r"curve\s+(.*)", text)
    if not m:
        return float(text.strip("{} "))
    out, f = {}, None
    for tok in m.group(1).replace("}", " ").split():
        if tok.startswith("x"):
            f = float(tok[1:])
            continue
        if f is None:
            f = 0.0
        out[int(round(f))] = float(tok)
        f += 1
    return out


def _knob(block, name):
    m = re.search(r"^\s*%s\s+(\{.*\}|\S+)\s*$" % name, block, re.M)
    return m.group(1) if m else None


def _split3(v):
    """'{{curve ..} {curve ..} {curve ..}}' -> three strings"""
    v = v.strip()[1:-1]
    parts, depth, cur = [], 0, ""
    for ch in v:
        if ch == "{":
            depth += 1
        if depth > 0:
            cur += ch
        if ch == "}":
            depth -= 1
            if depth == 0:
                parts.append(cur)
                cur = ""
        elif depth == 0 and ch not in " \t":
            cur += ch
        elif depth == 0 and cur:
            parts.append(cur)
            cur = ""
    if cur:
        parts.append(cur)
    return parts


def _first(v):
    """a knob that may be animated ({{curve x1001 27.99 ...}}) -> its first value"""
    v = v.strip()
    while v.startswith("{") and v.endswith("}") and "curve" not in v[1:4]:
        inner = v[1:-1].strip()
        if inner == v:
            break
        v = inner
        if v.startswith("curve"):
            break
    c = _curve("{" + v + "}" if v.startswith("curve") else v)
    return c if isinstance(c, float) else c[min(c)]


def _at(c, f):
    return c if isinstance(c, float) else c.get(f, c[min(c, key=lambda k: abs(k - f))])


def euler_zxy(rx, ry, rz):
    """Nuke rot_order ZXY (Z first, then X, then Y), degrees -> 3x3"""
    x, y, z = np.radians([rx, ry, rz])
    Rx = np.array([[1, 0, 0], [0, math.cos(x), -math.sin(x)], [0, math.sin(x), math.cos(x)]])
    Ry = np.array([[math.cos(y), 0, math.sin(y)], [0, 1, 0], [-math.sin(y), 0, math.cos(y)]])
    Rz = np.array([[math.cos(z), -math.sin(z), 0], [math.sin(z), math.cos(z), 0], [0, 0, 1]])
    return Ry @ Rx @ Rz


def zxy_from(R):
    x = math.asin(max(-1.0, min(1.0, -R[1, 2])))
    y = math.atan2(R[0, 2], R[2, 2])
    z = math.atan2(R[1, 0], R[1, 1])
    return np.degrees([x, y, z])


def read_nuke_camera(path, frames, own=False):
    """the solved CameraTracker of a .nk (its current solve, exported or not), else the last Camera3 that
    camtest did not write -> c2w (N,4,4) in Nuke axes, focal mm (N,), haperture mm"""
    txt = open(path, encoding="utf-8", errors="replace").read()
    tr = ro = fo = None
    for b in ([] if own else re.findall(r"^CameraTracker\s*\{\n(.*?)^\}", txt, re.M | re.S)):
        if _knob(b, "camRotate") and (_knob(b, "cameraIsSolved") or "true") == "true":
            tr, ro, fo = _knob(b, "camTranslate"), _knob(b, "camRotate"), _knob(b, "focalLength")
            fb = (_knob(b, "filmBackSize") or "{24 18}").strip("{}").split()
            hap = float(fb[0])
    if ro is None:
        blocks = [b for b in re.findall(r"^Camera\d?\s*\{\n(.*?)^\}", txt, re.M | re.S)
                  if own or "camtest" not in (_knob(b, "label") or "")]
        if not blocks:
            raise RuntimeError("no solved CameraTracker and no Camera node in %s" % path)
        b = blocks[-1]
        if (_knob(b, "rot_order") or "ZXY") != "ZXY":
            raise RuntimeError("the Nuke camera uses rot_order %s: only ZXY (the default) is read" % _knob(b, "rot_order"))
        tr, ro, fo = _knob(b, "translate"), _knob(b, "rotate"), _knob(b, "focal")
        hap = _first(_knob(b, "haperture") or "24.576")
    tr = [_curve(s) for s in _split3(tr or "{0 0 0}")]
    ro = [_curve(s) for s in _split3(ro)]
    fo = _curve(fo or "50")
    c2w, foc = [], []
    for f in frames:
        M = np.eye(4)
        M[:3, :3] = euler_zxy(*[_at(c, f) for c in ro])
        M[:3, 3] = [_at(c, f) for c in tr]
        c2w.append(M)
        foc.append(_at(fo, f))
    return np.array(c2w), np.array(foc), hap


def _curve_text(first, values):
    return "{curve x%d %s}" % (first, " ".join("%.6g" % v for v in values))


def write_nuke_camera(path, name, first, c2w_nk, focal_mm, hap, vap):
    eul = np.array([zxy_from(M[:3, :3]) for M in c2w_nk])
    eul = np.degrees(np.unwrap(np.radians(eul), axis=0))
    t = c2w_nk[:, :3, 3]
    with open(path, "w") as f:
        f.write("Camera3 {\n inputs 0\n")
        f.write(" translate {%s %s %s}\n" % tuple(_curve_text(first, t[:, k]) for k in range(3)))
        f.write(" rotate {%s %s %s}\n" % tuple(_curve_text(first, eul[:, k]) for k in range(3)))
        f.write(" focal %s\n" % ("{%s}" % _curve_text(first, focal_mm)))
        f.write(" haperture %.6g\n vaperture %.6g\n" % (hap, vap))
        f.write(" name %s\n label \"camtest\"\n}\n" % re.sub(r"\W", "_", name))


# ---------------------------------------------------------------- geometry helpers

def to_nuke(c2w_cv):
    out = np.array(c2w_cv, dtype=np.float64).copy()
    out[:, :3, :3] = F @ out[:, :3, :3] @ F
    out[:, :3, 3] = out[:, :3, 3] @ F
    return out


def rot_angle(R):
    return math.degrees(math.acos(max(-1.0, min(1.0, (np.trace(R) - 1) / 2))))


def relative(c2w):
    R0 = c2w[0, :3, :3]
    return np.array([R0.T @ M[:3, :3] for M in c2w])


def pan_tilt_roll(Rrel):
    """rotation relative to the first frame, in that camera's axes (Nuke: x right, y up, -z view)"""
    out = []
    for R in Rrel:
        x, y, z = zxy_from(R)
        out.append((y, x, z))
    return np.degrees(np.unwrap(np.radians(np.array(out)), axis=0))


def align(src_c2w, ref_c2w):
    """similarity putting src's world on ref's: rotation from all frames, scale/offset from the path"""
    M = sum(ref_c2w[i, :3, :3] @ src_c2w[i, :3, :3].T for i in range(len(ref_c2w)))
    U, _, Vt = np.linalg.svd(M)
    A = U @ np.diag([1, 1, np.sign(np.linalg.det(U @ Vt))]) @ Vt
    cs, cr = src_c2w[:, :3, 3] @ A.T, ref_c2w[:, :3, 3]
    ds, dr = cs - cs.mean(0), cr - cr.mean(0)
    den = (ds ** 2).sum()
    s = float((ds * dr).sum() / den) if den > 1e-12 else 1.0
    if not np.isfinite(s) or s <= 0:
        s = float(np.sqrt((dr ** 2).sum() / den)) if den > 1e-12 else 1.0
    t = cr.mean(0) - s * cs.mean(0)
    out = src_c2w.copy()
    out[:, :3, :3] = A @ src_c2w[:, :3, :3]
    out[:, :3, 3] = s * cs + t
    return out, A, s, t


def path_length(c2w):
    c = c2w[:, :3, 3]
    return float(np.linalg.norm(np.diff(c, axis=0), axis=1).sum())


# ---------------------------------------------------------------- frames

def frame_list(pattern, first, last, stride):
    pat = pattern.replace("\\", "/")
    m = re.search(r"(#+|%0(\d)d)", pat)
    if m:
        n = len(m.group(1)) if m.group(1).startswith("#") else int(m.group(2))
        files = [(f, pat[:m.start()] + str(f).zfill(n) + pat[m.end():]) for f in range(first, last + 1, stride)]
    else:
        d = pat if os.path.isdir(pat) else os.path.dirname(pat)
        allf = sorted(glob.glob(os.path.join(d, "*.png")) + glob.glob(os.path.join(d, "*.jpg"))
                      + glob.glob(os.path.join(d, "*.exr")))
        files = []
        for p in allf:
            mm = re.search(r"(\d+)\.\w+$", p)
            if mm and first <= int(mm.group(1)) <= last and (int(mm.group(1)) - first) % stride == 0:
                files.append((int(mm.group(1)), p))
    missing = [p for _, p in files if not os.path.isfile(p)]
    if missing:
        raise RuntimeError("missing frames, e.g. %s" % missing[0])
    if not files:
        raise RuntimeError("no frames found for %s" % pattern)
    return files


def _openexr():
    try:
        import OpenEXR
        import Imath
        return OpenEXR, Imath
    except ImportError:
        import subprocess
        print("installing OpenEXR (to read multi-layer EXRs)", flush=True)
        try:
            subprocess.check_call([sys.executable, "-m", "uv", "pip", "install", "--python", sys.executable, "OpenEXR"])
        except Exception:
            subprocess.check_call([sys.executable, "-m", "pip", "install", "OpenEXR"])
    import Imath
    import OpenEXR
    return OpenEXR, Imath


def read_exr_rgb(path, layer=""):
    """RGB of an EXR, any layout (R/G/B, beauty.r, Ci.r...), cropped to its display window -> float32"""
    OpenEXR, Imath = _openexr()
    f = OpenEXR.InputFile(path)
    h = f.header()
    names = list(h["channels"])
    cands = ([layer] if layer else []) + ["", "rgba", "beauty", "Ci", "RGBA", "rgb"]
    rgb = None
    for lay in cands:
        for trip in (("R", "G", "B"), ("r", "g", "b"), ("red", "green", "blue")):
            cn = [(lay + "." if lay else "") + c for c in trip]
            if all(c in names for c in cn):
                rgb = cn
                break
        if rgb:
            break
    if rgb is None:
        raise RuntimeError("no RGB in %s (channels: %s...); pass --exr-layer" % (path, ", ".join(names[:12])))
    dw, dp = h["dataWindow"], h["displayWindow"]
    w, hh = dw.max.x - dw.min.x + 1, dw.max.y - dw.min.y + 1
    pt = Imath.PixelType(Imath.PixelType.FLOAT)
    img = np.stack([np.frombuffer(f.channel(c, pt), np.float32).reshape(hh, w) for c in rgb], -1)
    W, H = dp.max.x - dp.min.x + 1, dp.max.y - dp.min.y + 1
    out = np.zeros((H, W, 3), np.float32)              # data window may be bigger (overscan) or smaller
    x0, y0 = dw.min.x - dp.min.x, dw.min.y - dp.min.y
    sx, sy = max(0, -x0), max(0, -y0)
    dx, dy = max(0, x0), max(0, y0)
    cw, ch = min(w - sx, W - dx), min(hh - sy, H - dy)
    if cw > 0 and ch > 0:
        out[dy:dy + ch, dx:dx + cw] = img[sy:sy + ch, sx:sx + cw]
    return out


def read_display(path, colorspace="srgb", layer=""):
    """any plate frame -> 8-bit display RGB (what the models see), (H, W)"""
    import cv2
    from .io.sequence import to_display
    if path.lower().endswith(".exr"):
        img = read_exr_rgb(path, layer)
        cs = colorspace if colorspace != "srgb" else "linear"     # an EXR is never display-referred
        return (to_display(img, cs) * 255 + 0.5).astype(np.uint8)
    img = cv2.imread(path, cv2.IMREAD_UNCHANGED)
    if img is None:
        raise RuntimeError("cannot read %s" % path)
    img = img[..., :3][..., ::-1] if img.ndim == 3 else np.repeat(img[..., None], 3, -1)
    if img.dtype == np.uint16:
        return (img / 257.0 + 0.5).astype(np.uint8)
    if img.dtype == np.uint8:
        return img
    return (to_display(img.astype(np.float32), colorspace if colorspace != "srgb" else "linear") * 255 + 0.5).astype(np.uint8)


def frame_size(path, layer=""):
    if path.lower().endswith(".exr"):
        OpenEXR, _ = _openexr()
        dp = OpenEXR.InputFile(path).header()["displayWindow"]
        return dp.max.y - dp.min.y + 1, dp.max.x - dp.min.x + 1
    import cv2
    return cv2.imread(path, cv2.IMREAD_UNCHANGED).shape[:2]


def prepare(files, out_dir, width, colorspace="srgb", layer=""):
    """8-bit copies at the models' size: -> paths, plate (H, W)"""
    import cv2
    d = os.path.join(out_dir, "_frames8")
    os.makedirs(d, exist_ok=True)
    paths = []
    size = frame_size(files[0][1], layer)
    for k, (f, p) in enumerate(files):
        q = os.path.join(d, "%05d.png" % f)
        if not os.path.isfile(q):
            img = read_display(p, colorspace, layer)
            h = int(round(img.shape[0] * width / img.shape[1] / 2)) * 2
            cv2.imwrite(q, cv2.resize(img, (width, h), interpolation=cv2.INTER_AREA)[..., ::-1])
            if k % 10 == 0:
                print("  frames %d/%d" % (k + 1, len(files)), flush=True)
        paths.append(q)
    return paths, size


# ---------------------------------------------------------------- models

def _weights_vggt(log):
    d = config.default_download_dir("camtest")
    p = os.path.join(d, "vggt_omega_1b_512.pt")
    if os.path.isfile(p):
        return p
    from huggingface_hub import hf_hub_download
    log("downloading facebook/VGGT-Omega vggt_omega_1b_512.pt (gated: accept it on Hugging Face first)")
    try:
        q = hf_hub_download(repo_id="facebook/VGGT-Omega", filename="vggt_omega_1b_512.pt", local_dir=d)
    except Exception as e:
        raise RuntimeError("VGGT-Omega weights not reachable (%s).\nAsk for access on "
                           "huggingface.co/facebook/VGGT-Omega, log in (huggingface-cli login), or put "
                           "vggt_omega_1b_512.pt in %s" % (e.__class__.__name__, d))
    if os.path.abspath(q) != os.path.abspath(p):
        os.replace(q, p)
    return p


def run_vggt_omega(paths, args, log):
    import torch
    from .models import vendor
    vendor.install("vggt_omega", log)
    vendor.use("vggt_omega")
    from vggt_omega.models import VGGTOmega
    from vggt_omega.utils.load_fn import load_and_preprocess_images
    from vggt_omega.utils.pose_enc import encoding_to_camera
    ckpt = _weights_vggt(log)
    model = VGGTOmega().to("cuda").eval()
    model.load_state_dict(torch.load(ckpt, map_location="cpu"))
    images = load_and_preprocess_images(paths, image_resolution=512).to("cuda")
    log("VGGT-Omega: %d frames at %dx%d" % (images.shape[0], images.shape[-1], images.shape[-2]))
    with torch.inference_mode():
        pr = model(images)
    ext, K = encoding_to_camera(pr["pose_enc"], pr["images"].shape[-2:])
    w2c = np.tile(np.eye(4), (ext.shape[1], 1, 1))
    w2c[:, :3, :] = ext[0].float().cpu().numpy()
    depth = np.squeeze(pr["depth"][0].float().cpu().numpy())        # (N, H, W)
    conf = np.squeeze(pr["depth_conf"][0].float().cpu().numpy())
    rgb = (images.permute(0, 2, 3, 1).float().cpu().numpy() * 255).astype(np.uint8)
    del model, pr
    torch.cuda.empty_cache()
    return dict(c2w=np.linalg.inv(w2c), K=K[0].float().cpu().numpy(), depth=depth, conf=conf, rgb=rgb)


def run_da3(paths, args, log):
    import torch
    from .models import vendor
    vendor.install("DA3", log)
    vendor.use("DA3")
    from depth_anything_3.api import DepthAnything3
    name = args.da3_model
    log("Depth Anything 3: %s (downloaded from Hugging Face the first time)" % name)
    cache = config.default_download_dir(os.path.join("camtest", "hf"))   # your model folder, not C:\Users\...\.cache
    log("model files in %s" % cache)
    model = DepthAnything3.from_pretrained(name, cache_dir=cache).to(device=torch.device("cuda"))
    log("process_res %d, %s" % (args.da3_res, "ray pose" if args.da3_ray_pose else "camera head"))
    p = model.inference(paths, process_res=args.da3_res, use_ray_pose=args.da3_ray_pose)
    ext = np.asarray(p.extrinsics, np.float64)
    w2c = np.tile(np.eye(4), (len(ext), 1, 1))
    w2c[:, :ext.shape[1], :] = ext[:, :4, :4] if ext.shape[1] == 4 else ext
    out = dict(c2w=np.linalg.inv(w2c), K=np.asarray(p.intrinsics, np.float64), depth=np.asarray(p.depth),
               conf=None if p.conf is None else np.asarray(p.conf), rgb=np.asarray(p.processed_images))
    del model
    torch.cuda.empty_cache()
    return out


def run_vipe(paths, args, log):
    """read what `vipe infer --image-dir <_frames8>` wrote (ViPE needs its own environment)"""
    r = args.vipe_results
    if not r or not os.path.isdir(r):
        raise RuntimeError("--vipe-results <folder of ViPE's output> is needed (ViPE runs on its own)")
    pose = sorted(glob.glob(os.path.join(r, "pose", "*.npz")))
    intr = sorted(glob.glob(os.path.join(r, "intrinsics", "*.npz")))
    if not pose or not intr:
        raise RuntimeError("no pose/*.npz or intrinsics/*.npz in %s" % r)
    pz, iz = np.load(pose[-1]), np.load(intr[-1])
    c2w_all, inds = pz["data"], pz["inds"]
    k = iz["data"]
    n = len(paths)
    c2w = np.tile(np.eye(4), (n, 1, 1))
    for j, i in enumerate(inds):
        if i < n:
            c2w[i] = c2w_all[j]
    if len(inds) < n:
        log("ViPE gave %d poses for %d frames" % (len(inds), n))
    K = np.tile(np.eye(3), (n, 1, 1))
    kk = k if k.ndim == 2 else np.tile(k, (n, 1))
    for i in range(n):
        fx, fy, cx, cy = kk[min(i, len(kk) - 1)][:4]
        K[i] = [[fx, 0, cx], [0, fy, cy], [0, 0, 1]]
    import cv2
    h, w = cv2.imread(paths[0]).shape[:2]
    return dict(c2w=c2w, K=K, depth=None, conf=None, rgb=None, size=(h, w))


# ---------------------------------------------------------------- outputs

def cloud(res, c2w_world, step=4, conf_pct=40):
    """world points (Nuke axes) of every frame -> list of (N,3), list of (N,3) uint8, and per-frame P maps"""
    pts, cols, pmaps = [], [], []
    D, K = res["depth"], res["K"]
    for i in range(len(D)):
        d = D[i]
        h, w = d.shape
        Ki = K[i] if K.ndim == 3 else K
        sx = w / (2 * Ki[0, 2])                # intrinsics may be for another size than the depth
        sy = h / (2 * Ki[1, 2])
        fx, fy, cx, cy = Ki[0, 0] * sx, Ki[1, 1] * sy, Ki[0, 2] * sx, Ki[1, 2] * sy
        u, v = np.meshgrid(np.arange(w) + 0.5, np.arange(h) + 0.5)
        Xc = np.stack([(u - cx) / fx * d, (v - cy) / fy * d, d], -1)           # OpenCV camera
        Xn = Xc @ F                                                             # Nuke camera
        R, t = c2w_world[i, :3, :3], c2w_world[i, :3, 3]
        P = Xn @ R.T + t
        pmaps.append(P.astype(np.float32))
        ok = np.isfinite(d) & (d > 0)
        if res.get("conf") is not None:
            c = res["conf"][i]
            if c.shape == d.shape:
                ok &= c >= np.percentile(c[ok], conf_pct) if ok.any() else ok
        sel = np.zeros_like(ok)
        sel[::step, ::step] = True
        sel &= ok
        pts.append(P[sel])
        if res.get("rgb") is not None and res["rgb"][i].shape[:2] == d.shape:
            cols.append(res["rgb"][i][sel])
        else:
            cols.append(np.full((int(sel.sum()), 3), 200, np.uint8))
    return pts, cols, pmaps


def write_ply(path, pts, cols):
    P, C = np.concatenate(pts), np.concatenate(cols)
    with open(path, "wb") as f:
        f.write(("ply\nformat binary_little_endian 1.0\nelement vertex %d\nproperty float x\nproperty float y\n"
                 "property float z\nproperty uchar red\nproperty uchar green\nproperty uchar blue\nend_header\n"
                 % len(P)).encode())
        rec = np.zeros(len(P), dtype=[("x", "<f4"), ("y", "<f4"), ("z", "<f4"), ("r", "u1"), ("g", "u1"), ("b", "u1")])
        rec["x"], rec["y"], rec["z"] = P[:, 0], P[:, 1], P[:, 2]
        rec["r"], rec["g"], rec["b"] = C[:, 0], C[:, 1], C[:, 2]
        f.write(rec.tobytes())


def write_p_exrs(out, model, files, res, pmaps, size, every):
    """plate-sized EXRs (same format as the plate, so they line up in Nuke) holding only P (world position),
    one frame out of `every`. The colour comes from your own plate (PositionToPoints' second input)."""
    import cv2
    from .io.exr_writer import HALF, write_exr
    for old in glob.glob(os.path.join(out, "%s_P.*.exr" % model)):
        os.remove(old)
    H, W = size
    for j, (f, _) in enumerate(files):
        if j % every and j != len(files) - 1:
            continue
        P = cv2.resize(pmaps[j], (W, H), interpolation=cv2.INTER_NEAREST)   # no fake points between depths
        ch = {"P.red": (P[..., 0], HALF), "P.green": (P[..., 1], HALF), "P.blue": (P[..., 2], HALF)}
        write_exr(os.path.join(out, "%s_P.%04d.exr" % (model, f)), ch, {"camtest/model": model})


def report(out, model, frames, ref_c2w, ref_focal, hap, c2w_al, focal_mm, s, t_s):
    rr, rm = relative(ref_c2w), relative(c2w_al)
    err = np.array([rot_angle(a.T @ b) for a, b in zip(rr, rm)])
    step_err = np.array([rot_angle((rr[i - 1].T @ rr[i]).T @ (rm[i - 1].T @ rm[i])) for i in range(1, len(rr))])
    ptr_r, ptr_m = pan_tilt_roll(rr), pan_tilt_roll(rm)
    span = np.abs(ptr_r).max(0)
    cr, cm = ref_c2w[:, :3, 3], c2w_al[:, :3, 3]
    plen = path_length(ref_c2w)
    pos = np.linalg.norm(cr - cm, axis=1)
    lines = [
        "%s against the Nuke track, frames %d-%d (%d frames)" % (nice(model), frames[0], frames[-1], len(frames)),
        "time: %.1f s" % t_s,
        "",
        "rotation (relative to the first frame, does not depend on how the worlds are oriented)",
        "  mean error  %.3f deg" % err.mean(),
        "  max error   %.3f deg (frame %d)" % (err.max(), frames[int(err.argmax())]),
        "  frame-to-frame jitter (mean)  %.4f deg" % step_err.mean(),
        "  your camera turns: pan %.2f, tilt %.2f, roll %.2f deg at most" % tuple(span),
        "",
        "focal (haperture %.3g mm)" % hap,
        "  Nuke %.2f mm   model %.2f mm (min %.2f, max %.2f)" % (np.median(ref_focal), np.median(focal_mm),
                                                               focal_mm.min(), focal_mm.max()),
        "",
        "position (after putting the model's world on yours, scale %.4g)" % s,
        "  your camera path: %.4g units" % plen,
        "  mean distance %.4g units (%.1f%% of the path)" % (pos.mean(), 100 * pos.mean() / max(plen, 1e-9)),
    ]
    if plen < 1e-6:
        lines.append("  the camera hardly moves: judge the rotation and the focal, not the position")
    with open(os.path.join(out, "%s_report.txt" % model), "w") as f:
        f.write("\n".join(lines) + "\n\nframe  rot_err_deg  pan_nuke pan_model  tilt_nuke tilt_model  roll_nuke roll_model\n")
        for i, fr in enumerate(frames):
            f.write("%d  %.4f  %.3f %.3f  %.3f %.3f  %.3f %.3f\n" % (fr, err[i], ptr_r[i, 0], ptr_m[i, 0], ptr_r[i, 1],
                                                                     ptr_m[i, 1], ptr_r[i, 2], ptr_m[i, 2]))
    with open(os.path.join(out, "%s_curves.json" % model), "w") as f:
        json.dump({"frames": [int(x) for x in frames], "err": err.tolist(), "nuke": ptr_r.tolist(),
                   "model": ptr_m.tolist(), "focal": focal_mm.tolist(), "nuke_focal": ref_focal.tolist()}, f)
    print("\n".join(lines))


def compare_png(out):
    curves = {}
    for p in sorted(glob.glob(os.path.join(out, "*_curves.json"))):
        curves[os.path.basename(p)[:-len("_curves.json")]] = json.load(open(p))
    if not curves:
        return
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    fig, ax = plt.subplots(4, 1, figsize=(10, 12), sharex=True)
    first = next(iter(curves.values()))
    fr = first["frames"]
    nk = np.array(first["nuke"])
    for k, lab in enumerate(("pan (deg)", "tilt (deg)", "roll (deg)")):
        ax[k].plot(fr, nk[:, k], "k", lw=2.5, label="Nuke track")
        for m, c in curves.items():
            ax[k].plot(c["frames"], np.array(c["model"])[:, k], lw=1.5, label=nice(m))
        ax[k].set_ylabel(lab)
        ax[k].grid(alpha=0.3)
    for m, c in curves.items():
        ax[3].plot(c["frames"], c["err"], lw=1.5, label="%s (mean %.2f deg)" % (nice(m), np.mean(c["err"])))
    ax[3].set_ylabel("rotation error (deg)")
    ax[3].set_xlabel("frame")
    ax[3].grid(alpha=0.3)
    ax[0].legend()
    ax[3].legend()
    fig.suptitle("Camera against the Nuke CameraTracker")
    fig.tight_layout()
    fig.savefig(os.path.join(out, "camtest_compare.png"), dpi=110)


# ---------------------------------------------------------------- main

def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--model", choices=MODELS + ("compare",), required=True)
    ap.add_argument("--frames", help="plate frames: shot.####.png (or the folder)")
    ap.add_argument("--first", type=int)
    ap.add_argument("--last", type=int)
    ap.add_argument("--stride", type=int, default=1, help="use one frame out of N (memory)")
    ap.add_argument("--nk", help="your Nuke script with the exported Camera")
    ap.add_argument("--out", help="output folder (default: next to the .nk, camtest/)")
    ap.add_argument("--colorspace", default="srgb", choices=("srgb", "linear", "acescg"),
                    help="of the plate (EXR: linear or acescg)")
    ap.add_argument("--exr-layer", default="", help="EXR layer holding the image (default: R G B, beauty, Ci)")
    ap.add_argument("--width", type=int, default=1024, help="width of the frames given to the models")
    ap.add_argument("--da3-model", default="depth-anything/DA3NESTED-GIANT-LARGE-1.1")
    ap.add_argument("--da3-res", type=int, default=504)
    ap.add_argument("--p-every", type=int, default=1, help="write the P EXR of one frame out of N (default: every frame)")
    ap.add_argument("--da3-ray-pose", action="store_true", help="DA3: camera from its ray maps, not its camera head")
    ap.add_argument("--rescore", action="store_true",
                    help="compare a run made before (same --model / --tag) with the camera of --nk, without the GPU")
    ap.add_argument("--tag", default="", help="suffix of the output names, to keep several runs of one model")
    ap.add_argument("--vipe-results", help="ViPE's output folder (vipe infer -o ...)")
    a = ap.parse_args(argv)
    out = a.out or os.path.join(os.path.dirname(os.path.abspath(a.nk or ".")), "camtest")
    os.makedirs(out, exist_ok=True)
    if a.model == "compare":
        compare_png(out)
        return 0
    if not (a.frames and a.first is not None and a.last is not None and a.nk):
        ap.error("--frames, --first, --last and --nk are needed")
    log = lambda m: print(m, flush=True)
    files = frame_list(a.frames, a.first, a.last, a.stride)
    frames = [f for f, _ in files]
    if a.rescore:
        H, W = frame_size(files[0][1], a.exr_layer)
        paths = None
    else:
        paths, (H, W) = prepare(files, out, a.width, a.colorspace, a.exr_layer)
        log("%d frames (%d-%d), plate %dx%d. 8-bit copies for the models: %s" % (
            len(frames), frames[0], frames[-1], W, H, os.path.dirname(paths[0])))
    ref_c2w, ref_focal, hap = read_nuke_camera(a.nk, frames)
    vap = hap * H / W
    import time
    key = a.model + ("_" + re.sub(r"\W", "", a.tag) if a.tag else "")
    t0 = time.time()
    raw = os.path.join(out, "%s_raw.npz" % key)
    if a.rescore:                              # same model output, new Nuke track: no GPU, a few seconds
        camnk = os.path.join(out, "%s_camera.nk" % key)
        if os.path.isfile(raw):
            z = np.load(raw)
            if [int(x) for x in z["frames"]] != frames:
                raise RuntimeError("%s was made for other frames: run the model again" % raw)
            res = dict(c2w=z["c2w"], K=z["K"], depth=None, conf=None, rgb=None,
                       size=tuple(int(x) for x in z["size"]))
            dt = float(z["time"])
        elif os.path.isfile(camnk):            # runs made before _raw.npz existed: their camera .nk is enough
            c_nk, f_nk, h_nk = read_nuke_camera(camnk, frames, own=True)
            w0 = 1000.0
            res = dict(c2w=to_nuke(c_nk), depth=None, conf=None, rgb=None, size=(int(w0 * H / W), int(w0)),
                       K=np.array([[[f / h_nk * w0, 0, w0 / 2], [0, f / h_nk * w0, w0 * H / W / 2], [0, 0, 1]]
                                   for f in f_nk]))
            dt = 0.0
        else:
            raise RuntimeError("nothing to rescore for %s in %s: run the model first" % (key, out))
        log("rescoring %s against %s" % (key, a.nk))
    else:
        res = {"vggt_omega": run_vggt_omega, "da3": run_da3, "vipe": run_vipe}[a.model](paths, a, log)
        dt = time.time() - t0
        sz = res["depth"].shape[-2:] if res.get("depth") is not None else res["size"]
        np.savez(raw, c2w=res["c2w"], K=res["K"], frames=np.array(frames), size=np.array(sz), time=dt)
    c2w = to_nuke(res["c2w"])
    K = res["K"] if res["K"].ndim == 3 else np.tile(res["K"], (len(frames), 1, 1))
    w_model = res["depth"].shape[-1] if res.get("depth") is not None else res["size"][1]
    w_k = 2 * K[:, 0, 2]                       # the size the intrinsics are given for
    focal_mm = K[:, 0, 0] / np.where(w_k > 0, w_k, w_model) * hap
    c2w_al, A, s, t = align(c2w, ref_c2w)
    write_nuke_camera(os.path.join(out, "%s_camera.nk" % key), "Camera_%s" % key, frames[0], c2w_al,
                      focal_mm, hap, vap)
    if a.stride != 1:
        log("stride %d: the camera has a key every %d frames" % (a.stride, a.stride))
    if res.get("depth") is not None:
        res_al = dict(res)
        res_al["depth"] = res["depth"] * s     # the world was scaled by s
        pts, cols, pmaps = cloud(res_al, c2w_al)
        write_ply(os.path.join(out, "%s_points.ply" % key), pts[::max(1, len(pts) // 12)],
                  cols[::max(1, len(cols) // 12)])
        write_p_exrs(out, key, files, res, pmaps, (H, W), max(1, a.p_every // a.stride))
    report(out, key, frames, ref_c2w, ref_focal, hap, c2w_al, focal_mm, s, dt)
    compare_png(out)
    log("\nwritten in %s" % out)
    return 0


if __name__ == "__main__":
    sys.exit(main())
