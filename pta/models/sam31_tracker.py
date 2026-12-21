"""
SAM 3.1 multiplex tracker (Meta, March 2026) in place of SAM 2.1 for following the people through the
shot: every object goes through one shared pass instead of one pass each (Meta: ~7x faster at 128
objects, half the VRAM, better on 6 of 7 tracking benchmarks).

Same calls as models/sam2.py (add_mask, set_key, objects, propagate, release), so the People page,
the live clicks and the shot run do not change. Experimental: models/tracker.py falls back to SAM 2.1
if this one fails to load.

Code: vendor/sam3 (github.com/facebookresearch/sam3). Weights: facebook/sam3.1 on Hugging Face
(sam3.1_multiplex.pt, access request on its page), in models/sam3/. The fp16 file SAM 3.1 "Find"
uses (Comfy-Org) is ComfyUI's format and cannot be read by Meta's code.
"""

import contextlib
import os

import numpy as np
import torch

from .. import config
from . import vendor

CKPT, SUBDIR = "sam3.1_multiplex.pt", "sam3"
REPO = "facebook/sam3.1"


def download(log=print):
    vendor.install("sam3", log)
    if config.find_model(CKPT, SUBDIR):
        log("already there: %s" % CKPT)
        return
    from huggingface_hub import hf_hub_download
    d = config.default_download_dir(SUBDIR)
    log("downloading %s/%s" % (REPO, CKPT))
    hf_hub_download(repo_id=REPO, filename="config.json", local_dir=d)
    hf_hub_download(repo_id=REPO, filename=CKPT, local_dir=d)
    log("done: %s" % os.path.join(d, CKPT))


class SAM31Video(object):
    """One shot: frames_dir holds 00000.jpg, 00001.jpg... (working size)."""

    def __init__(self, frames_dir, log=print, ckpt=None):
        vendor.use("sam3")
        from sam3.model_builder import build_sam3_multiplex_video_model
        from sam3.model.video_tracking_multiplex_demo import VideoTrackingMultiplexDemo
        if not torch.cuda.is_available():
            raise RuntimeError("the SAM 3.1 tracker needs an NVIDIA GPU")
        ckpt = ckpt or config.require_model(CKPT, SUBDIR, "Download it in the app: Models (SAM 3.1 tracker).")
        log("loading SAM 3.1 tracker %s" % os.path.basename(ckpt))
        self.device = torch.device("cuda")
        self.m = build_sam3_multiplex_video_model(checkpoint_path=ckpt, load_from_HF=False,
                                                  strict_state_dict_loading=False, device="cuda")
        self.m.eval()
        self._base = VideoTrackingMultiplexDemo     # its frame-folder init_state and plain propagation
        n = len([f for f in os.listdir(frames_dir) if f.lower().endswith(".jpg")])
        with self._ctx():
            self.state = self._base.init_state(self.m, frames_dir, offload_video_to_cpu=True,
                                               offload_state_to_cpu=n > 150)
        self.n = n
        self.h = int(self.state["video_height"])
        self.w = int(self.state["video_width"])

    def _ctx(self):
        stack = contextlib.ExitStack()
        stack.enter_context(torch.inference_mode())
        stack.enter_context(torch.autocast("cuda", dtype=torch.bfloat16))
        return stack

    @staticmethod
    def _mask(obj_ids, masks, obj):
        obj_ids = [int(o) for o in obj_ids]
        if obj not in obj_ids or masks is None:
            return None
        return (masks[obj_ids.index(obj)] > 0.0).float().cpu().numpy().squeeze().astype(bool)

    def _points(self, pts):
        """frame pixels -> 0..1"""
        a = np.asarray(pts, np.float32).reshape(-1, 2) / np.array([self.w, self.h], np.float32)
        return torch.from_numpy(np.clip(a, 0.0, 1.0))

    def add_mask(self, frame, obj, mask):
        with self._ctx():
            m = torch.from_numpy(np.asarray(mask, bool)).float()[None]
            _, ids, _, vmask = self.m.add_new_masks(self.state, int(frame), [int(obj)], m)
        return self._mask(ids, vmask, int(obj))

    def _click(self, frame, obj, pts, labels):
        _, ids, _, vmask = self.m.add_new_points(
            self.state, int(frame), int(obj), self._points(pts), torch.tensor(labels, dtype=torch.int32),
            clear_old_points=True, rel_coordinates=True)
        return self._mask(ids, vmask, int(obj))

    def set_key(self, frame, obj, base=None, points=()):
        """same as SAM2Video.set_key: your mask on that frame when you started + your clicks replayed"""
        frame, obj = int(frame), int(obj)
        with self._ctx():
            if obj in self.state["obj_id_to_idx"]:
                try:
                    self.m.clear_all_points_in_frame(self.state, frame, obj, need_output=False)
                except Exception:
                    pass
            if base is not None and np.asarray(base).any():
                m = self._edit(frame, obj, np.asarray(base, bool), points)
                t = torch.from_numpy(m).float()[None]
                _, ids, _, vmask = self.m.add_new_masks(self.state, frame, [obj], t)
                return self._mask(ids, vmask, obj)
            m = None
            pts = [(float(x), float(y)) for x, y, _ in points]
            lab = [int(l) for _, _, l in points]
            for i in range(len(pts)):
                m = self._click(frame, obj, pts[:i + 1], lab[:i + 1])
        return m

    def _edit(self, frame, obj, base, points):
        """base mask + clicks: left click adds the part under it, right click removes it"""
        tmp = 100000 + obj
        m = base.copy()
        h, w = m.shape
        try:
            for x, y, l in points:
                r = self._click(frame, tmp, [(x, y)], [1])
                if r is None or r.shape != m.shape:
                    continue
                if l:
                    m |= r
                    continue
                cut = r & m
                if cut.sum() > 0.5 * max(m.sum(), 1):
                    import cv2
                    _, lab = cv2.connectedComponents(cut.astype(np.uint8))
                    xi, yi = min(w - 1, max(0, int(x))), min(h - 1, max(0, int(y)))
                    cut = lab == lab[yi, xi] if lab[yi, xi] else np.zeros_like(cut)
                    if cut.sum() > 0.5 * max(m.sum(), 1):
                        continue
                m &= ~cut
        finally:
            try:
                self.m.remove_object(self.state, tmp, need_output=False)
            except Exception:
                pass
        return m

    def objects(self):
        return [int(o) for o in self.state["obj_ids"]]

    def propagate(self, progress=None, check=lambda: None):
        """-> {frame: {obj: (h, w) bool}}: forward from the first keyframe, backward from the last one,
        each frame keeps the pass from its nearest keyframe (as with SAM 2.1)."""
        st = self.state
        if not st["obj_ids"]:
            return {}
        with self._ctx():
            self.m.propagate_in_video_preflight(st)
        conds = sorted(int(t) for t in st["output_dict"]["cond_frame_outputs"])
        if not conds:
            return {}
        first, last = conds[0], conds[-1]
        total = (self.n - first) + (last + 1)
        done = [0]

        def run(start, reverse):
            res = {}
            for out in self._base.propagate_in_video(self.m, st, start, self.n, reverse):
                check()
                f, ids, vmask = out[0], out[1], out[3]
                masks = (vmask > 0.0).float().cpu().numpy()[:, 0].astype(bool)
                res[int(f)] = {int(o): masks[k] for k, o in enumerate(ids)}
                done[0] += 1
                if progress:
                    progress(min(done[0], total), total)
            return res

        with self._ctx():
            fwd = run(first, False)
            st["output_dict"]["non_cond_frame_outputs"].clear()   # the backward pass starts clean
            for d in st.get("output_dict_per_obj", {}).values():
                d.get("non_cond_frame_outputs", {}).clear()
            st["frames_already_tracked"] = {}
            bwd = run(last, True) if last > 0 else {}

        def pick(f, o):
            d_f = min((f - t for t in conds if t <= f), default=None)
            d_b = min((t - f for t in conds if t >= f), default=None)
            if f in fwd and o in fwd[f] and (d_b is None or f not in bwd or (d_f is not None and d_f <= d_b)):
                return fwd[f][o]
            return bwd.get(f, {}).get(o)

        out = {}
        for f in range(self.n):
            objs = set(fwd.get(f, {})) | set(bwd.get(f, {}))
            out[f] = {o: m for o in objs for m in [pick(f, o)] if m is not None}
        return out

    def release(self):
        self.m = self.state = None
        if torch.cuda.is_available():
            torch.cuda.empty_cache()
