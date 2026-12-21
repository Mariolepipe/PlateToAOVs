"""Code of the optional models (Depth Pro 2, DVD, SAM 3.1 tracker): cloned into vendor/
and its few extra packages installed into the app's Python, the first time you download that model
(Models window). Nothing here runs unless you pick one of these models."""

import os
import subprocess
import sys

from .. import config

REPOS = {   # name in vendor/ -> (git url, a file that proves the clone is complete)
    "depth_pro_2": ("https://github.com/apple-aiml-research/ml-depth-pro-2.git", "src/depth_pro_2/model.py"),
    "sam3": ("https://github.com/facebookresearch/sam3.git", "sam3/model_builder.py"),
    "DVD": ("https://github.com/EnVision-Research/DVD.git", "diffsynth/pipelines/wan_video_new_determine.py"),
    # Camera and point cloud (and the camera test, pta.camtest)
    "DA3": ("https://github.com/ByteDance-Seed/Depth-Anything-3.git", "src/depth_anything_3/api.py"),
    # camera test only (pta.camtest), not used by the app
    "vggt_omega": ("https://github.com/facebookresearch/vggt-omega.git", "vggt_omega/models/vggt_omega.py"),
}
# packages each one needs on top of install/requirements.txt (torch stays pinned by install/constraints.txt)
PACKAGES = {
    "depth_pro_2": ["av>=14.1", "pillow-heif", "timm>=1.0.27,<1.1", "click"],
    "sam3": ["ftfy", "regex", "iopath>=0.1.10"],
    "DVD": ["modelscope", "ftfy", "sentencepiece", "protobuf", "peft", "matplotlib", "pandas", "imageio-ffmpeg"],
    "vggt_omega": ["einops", "safetensors", "matplotlib"],
    "DA3": ["einops", "addict", "omegaconf", "evo", "e3nn", "trimesh", "moviepy==1.0.3", "plyfile", "pycolmap",
            "pillow-heif", "imageio", "matplotlib"],
}
# folder inside the clone that goes on sys.path
SRC = {"depth_pro_2": "src", "DA3": "src"}


def path(name):
    return os.path.join(str(config.APP_DIR), "vendor", name)


def ready(name):
    return os.path.isfile(os.path.join(path(name), REPOS[name][1]))


def use(name):
    """put the clone on sys.path (raise a clear error if it is not there)"""
    if not ready(name):
        raise RuntimeError("%s code missing in vendor/%s: download it in the app (Models window)." % (name, name))
    d = os.path.join(path(name), SRC.get(name, ""))
    if d not in sys.path:
        if name == "DVD":                       # its top-level "utils" / "examples" must not hide other modules
            sys.path.append(d)
        else:
            sys.path.insert(0, d)
    return d


def install(name, log=print):
    """clone the repo (once) and install its extra packages"""
    url, _ = REPOS[name]
    d = path(name)
    if not ready(name):
        log("cloning %s into %s" % (url, d))
        subprocess.check_call(["git", "clone", "--depth", "1", url, d])
    pk = PACKAGES.get(name)
    if pk:
        log("installing %s" % " ".join(pk))
        cons = os.path.join(str(config.APP_DIR), "install", "constraints.txt")
        if not os.path.isfile(cons):              # installed before 1.3: setup.bat wrote it at the top
            cons = os.path.join(str(config.APP_DIR), "constraints.txt")
        extra = ["--constraint", cons, "--extra-index-url", "https://download.pytorch.org/whl/cu130",
                 "--index-strategy", "unsafe-best-match"] if os.path.isfile(cons) else []
        try:
            subprocess.check_call([sys.executable, "-m", "uv", "pip", "install", "--python", sys.executable] + pk + extra)
        except Exception:
            subprocess.check_call([sys.executable, "-m", "pip", "install"] + pk
                                  + (["--constraint", cons] if os.path.isfile(cons) else []))
    return d


def url_download(url, dst, log=print):
    """plain https download with a percent line the Models window can read"""
    import urllib.request
    if os.path.isfile(dst) and os.path.getsize(dst) > 1e6:
        log("already there: %s" % dst)
        return dst
    os.makedirs(os.path.dirname(dst), exist_ok=True)
    log("downloading %s" % url)
    tmp = dst + ".part"
    last = [-1]

    def hook(b, bs, total):
        if total > 0:
            p = min(100, b * bs * 100 // total)
            if p != last[0]:
                last[0] = p
                print("  %3d%%" % p, flush=True)
    urllib.request.urlretrieve(url, tmp, hook)
    os.replace(tmp, dst)
    log("done: %s" % dst)
    return dst
