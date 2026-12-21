"""DVD (Deterministic Video Depth, HKUST(GZ) and others, ICML 2026 workshop spotlight): Wan 2.1 1.3B turned
into a one-pass depth regressor. Detailed edges and steady in time. It gives RELATIVE depth (a normalised
disparity per window): the windows are chained with scale + shift on their shared frames, like the
official script, and the pipeline brings the result to MoGe's metres when MoGe runs.

Code: vendor/DVD (github.com/EnVision-Research/DVD). Weights: FayeHongfeiZhang/DVD (dvd_1.1.safetensors)
+ the Wan 2.1 1.3B DiT and VAE it starts from (Wan-AI/Wan2.1-T2V-1.3B, Apache-2.0), in models/dvd/.
Same calls as test_script/test_single_video.py of the official repo."""

import os

import numpy as np
import torch
import torch.nn.functional as F

from .. import config
from . import vendor
from .base import device, free_vram

SUBDIR = "dvd"
CKPT = "dvd_1.1.safetensors"
WAN = "Wan-AI/Wan2.1-T2V-1.3B"
WAN_DIT, WAN_VAE = "diffusion_pytorch_model.safetensors", "Wan2.1_VAE.pth"
DENOISE_STEP = 0.5                         # ckpt/model_config.yaml
LORA_RANK, LORA_TARGETS = 512, ["q", "k", "v", "o", "ffn.0", "ffn.2"]


def root():
    p = config.find_model(CKPT, SUBDIR)
    return os.path.dirname(p) if p else config.default_download_dir(SUBDIR)


def wan_dir(r=None):
    return os.path.join(r or root(), *WAN.split("/"))


def download(log=print):
    vendor.install("DVD", log)
    from huggingface_hub import hf_hub_download
    r = root()
    if config.find_model(CKPT, SUBDIR):
        log("already there: %s" % CKPT)
    else:
        log("downloading FayeHongfeiZhang/DVD/%s" % CKPT)
        hf_hub_download(repo_id="FayeHongfeiZhang/DVD", filename=CKPT, local_dir=r)
    for f in (WAN_DIT, WAN_VAE):
        if os.path.isfile(os.path.join(wan_dir(r), f)):
            log("already there: %s" % f)
            continue
        log("downloading %s/%s" % (WAN, f))
        hf_hub_download(repo_id=WAN, filename=f, local_dir=wan_dir(r))
    log("done: %s" % r)


def frame_size(W, H, short=480):
    """official resize_for_training_scale (height 480, width 640 by default), multiples of 16"""
    ratio = max(short / float(H), (short * 4 / 3.0) / float(W))
    h, w = int(np.ceil(H * ratio)), int(np.ceil(W * ratio))
    return (w + 15) // 16 * 16, (h + 15) // 16 * 16


def windows(T, size=81, overlap=21):
    """official get_window_index"""
    if T <= size:
        return [(0, T)]
    res = [(0, size)]
    start = size - overlap
    while start < T:
        end = start + size
        if end < T:
            res.append((start, end))
            start += size - overlap
        else:
            res.append((max(0, T - size), T))
            break
    return res


def chain(parts, spans, T):
    """official overlap alignment: each window scaled + shifted onto the previous one, cross-faded"""
    out, prev_end = None, None
    for t, (start, end) in zip(parts, spans):
        if out is None:
            out, prev_end = t, end
            continue
        ov = prev_end - start
        if ov > 0:
            ref, cur = out[-ov:], t[:ov]
            a00, a01, a11 = (cur * cur).sum(), cur.sum(), float(cur.size)
            b0, b1 = (cur * ref).sum(), ref.sum()
            det = a00 * a11 - a01 * a01
            s, sh = ((a11 * b0 - a01 * b1) / det, (-a01 * b0 + a00 * b1) / det) if det != 0 else (1.0, 0.0)
            s = float(np.clip(s, 0.7, 1.5))
            al = np.maximum(t * s + sh, 0)
            w = np.linspace(0, 1, ov, dtype=np.float32).reshape(ov, 1, 1)
            out = np.concatenate([out[:-ov], (1 - w) * ref + w * al[:ov], al[ov:]], 0)
        else:
            out = np.concatenate([out, t], 0)
        prev_end = end
    return out[:T]


class DVD(object):
    def __init__(self, log=print):
        vendor.use("DVD")
        from peft import LoraConfig, inject_adapter_in_model
        from peft.tuners.lora.layer import Linear as LoraLinear
        from safetensors.torch import load_file
        from diffsynth.pipelines.wan_video_new_determine import ModelConfig, WanVideoPipeline
        r = root()
        ck = config.require_model(CKPT, SUBDIR, "Download it in the app: Models (DVD).")
        dit, vae = os.path.join(wan_dir(r), WAN_DIT), os.path.join(wan_dir(r), WAN_VAE)
        for f in (dit, vae):
            if not os.path.isfile(f):
                raise FileNotFoundError("%s missing: download DVD in the app (Models)." % f)
        log("loading DVD 1.1 (Wan 2.1 1.3B)")
        pipe = WanVideoPipeline.from_pretrained(torch_dtype=torch.bfloat16, device="cpu",
                                                model_configs=[ModelConfig(path=dit), ModelConfig(path=vae)],
                                                tokenizer_config=ModelConfig(path=r), skip_download=True)
        pipe.scheduler.set_timesteps(training=True, denoise_step=DENOISE_STEP)
        sd = load_file(ck, device="cpu")
        sd = {k[len("pipe.dit."):]: v for k, v in sd.items() if k.startswith("pipe.dit.")} or sd
        lora = [v for k, v in sd.items() if "lora_A" in k]
        if lora:                                  # the released file: DiT + its LoRA, merged as in the repo
            rank = int(lora[0].shape[0]) or LORA_RANK
            pipe.dit = inject_adapter_in_model(LoraConfig(r=rank, lora_alpha=rank, target_modules=LORA_TARGETS),
                                               pipe.dit, adapter_name="default")
            pipe.dit.load_state_dict(sd, strict=True)
            for m in pipe.dit.modules():
                if isinstance(m, LoraLinear):
                    m.merge()
        else:
            missing, _ = pipe.dit.load_state_dict(sd, strict=False)
            if len(missing) > 10:
                raise RuntimeError("DVD checkpoint does not match the Wan 2.1 DiT (%d keys missing)" % len(missing))
        del sd
        self.pipe = pipe
        self.dev = device()
        self.pipe.to(self.dev.type)

    def _window(self, x):
        """x: (1, T, 3, h, w) 0..1 -> (T, h, w) normalised disparity"""
        T = x.shape[1]
        pad = (1 - T % 4) % 4                    # 4n+1 frames
        if pad:
            x = torch.cat([x, x[:, -1:].repeat(1, pad, 1, 1, 1)], 1)
        n, (h, w) = x.shape[1], x.shape[-2:]
        o = self.pipe(prompt=[""], negative_prompt=[""], mode="regression", height=h, width=w, num_frames=n,
                      batch_size=1, input_image=x[:, 0], extra_images=x,
                      extra_image_frame_index=torch.ones([1, n]).to(self.pipe.device), input_video=x,
                      cfg_scale=1, seed=0, tiled=False, denoise_step=DENOISE_STEP)
        return np.asarray(o["depth"][0, :T]).mean(-1).astype(np.float32)

    def infer(self, frames_u8, short=480, size=81, overlap=21, progress=None, check=lambda: None):
        """frames_u8 (T, H, W, 3) uint8 sRGB -> (T, H, W) float32 normalised disparity (relative, near = high)"""
        T, H, W = frames_u8.shape[:3]
        w, h = frame_size(W, H, short)
        x = torch.from_numpy(np.ascontiguousarray(frames_u8)).permute(0, 3, 1, 2).float().div_(255.0)
        x = F.interpolate(x, size=(h, w), mode="bilinear", align_corners=False)[None]
        spans = windows(T, int(size), int(overlap))
        parts = []
        try:
            for k, (a, b) in enumerate(spans):
                check()
                parts.append(self._window(x[:, a:b]))
                if progress:
                    progress(b, T)
        finally:
            self.release()
        d = chain(parts, spans, T)
        d = F.interpolate(torch.from_numpy(d)[:, None], size=(H, W), mode="bilinear", align_corners=False)
        return d[:, 0].numpy()

    def release(self):
        self.pipe = None
        free_vram()
