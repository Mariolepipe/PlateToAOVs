"""Depth Pro 2 (Apple, November 2026): metric depth that is sharp at the edges and steady from frame
to frame, at the plate's own resolution (up to depthpro2_max_res). The video mode sees 16 frames at
a time with 4 shared, like the official command line.

Code: vendor/depth_pro_2 (github.com/apple-aiml-research/ml-depth-pro-2). Weights: models/depthpro2/,
straight from Apple's site. License of the weights: Apple research license, non-commercial."""

import os

import cv2
import numpy as np
import torch

from .. import config
from . import vendor
from .base import device, free_vram

CDN = "https://ml-site.cdn-apple.com/models/depth-pro-2"
FILES = {"s": "depthpro2-s-bgcc6f8bg3.pt", "b": "depthpro2-b-xb7m9egktw.pt",
         "l": "depthpro2-l-tegstu7fim.pt", "h": "depthpro2-h-eivtm5w7m5.pt"}
FOV = "depthpro2-fov-ew55zg4kq7.pt"
SUBDIR = "depthpro2"


def weights(size):
    return FILES[size], FOV


def download(size="l", log=print):
    vendor.install("depth_pro_2", log)
    for name in weights(size):
        if config.find_model(name, SUBDIR):
            log("already there: %s" % name)
            continue
        vendor.url_download("%s/%s" % (CDN, name), os.path.join(config.default_download_dir(SUBDIR), name), log)


class DepthPro2(object):
    def __init__(self, size="l", log=print):
        vendor.use("depth_pro_2")
        import dataclasses
        from depth_pro_2.model import PRESETS, create_model_and_transforms
        ck, fov = (config.require_model(n, SUBDIR, "Download it in the app: Models (Depth Pro 2).") for n in weights(size))
        cfg = dataclasses.replace(PRESETS["depthpro2-%s" % size], checkpoint_uri=ck, fov_checkpoint_uri=fov)
        log("loading Depth Pro 2 %s" % size.upper())
        self.dev = device()
        self.model, self.transform = create_model_and_transforms(cfg, device=self.dev)

    def infer(self, frames_u8, max_res=1920, window=16, overlap=4, fov_x=0.0, progress=None):
        """frames_u8: (T, H, W, 3) uint8 sRGB -> (T, h, w) float32 metres, focal length in pixels of (h, w)"""
        T, H, W = frames_u8.shape[:3]
        h, w = H, W
        if max_res > 0 and max(H, W) > max_res:
            s = max_res / float(max(H, W))
            h, w = int(round(H * s)), int(round(W * s))
        f_px = None
        if fov_x and fov_x > 0:                   # same camera as MoGe / P when you set the FOV
            import math
            f_px = 0.5 * w / math.tan(math.radians(fov_x) / 2.0)
        overlap = max(0, min(int(overlap), int(window) - 1))

        def frames():
            for f in frames_u8:
                if (h, w) != (H, W):
                    f = cv2.resize(f, (w, h), interpolation=cv2.INTER_AREA)
                yield self.transform(np.ascontiguousarray(f))

        out = np.zeros((T, h, w), np.float32)
        focal = None
        try:
            for i, p in enumerate(self.model.infer_video(frames(), window=int(window), overlap=overlap, f_px=f_px)):
                d = p["depth"].float()
                out[i] = torch.nan_to_num(d, nan=0.0, posinf=0.0).cpu().numpy()
                if focal is None and p.get("focallength_px") is not None:
                    focal = float(p["focallength_px"])
                if progress:
                    progress(i + 1, T)
        finally:
            self.release()
        return out, focal

    def release(self):
        self.model = None
        free_vram()
