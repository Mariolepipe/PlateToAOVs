"""The optional 1.2 models with fake versions (no weights, CPU): Depth Pro 2, the SAM 3.1 tracker falling
back to SAM 2.1, the Models window catalog, video plates, and that the default settings keep the old
caches. python tests/test_new_models.py"""
import os, sys, tempfile, shutil
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import numpy as np
from fakes import *
import pta.models.depthpro2 as DP


class FakeDP2:
    def __init__(self, size="l", log=print): log("loading Depth Pro 2 (fake) %s" % size)
    def infer(self, frames, max_res, window, overlap, fov_x, progress=None):
        progress and progress(len(frames), len(frames))
        return np.full((len(frames), H, W), 3.0, np.float32), 400.0


class FakeDVD:
    def __init__(self, log=print): pass
    def infer(self, frames, size, window, overlap, progress=None, check=None):
        d = np.zeros((len(frames), H, W), np.float32)
        d[:, :, : W // 2], d[:, :, W // 2:] = 0.5, 0.25       # two planes: near on the left
        return d


import pta.models.dvd as DVDM
DP.DepthPro2 = FakeDP2
DVDM.DVD = FakeDVD

from pta.config import Settings
from pta.pipeline import Job
from pta import model_catalog as MC

tmp = tempfile.mkdtemp()
try:
    pattern = make_plate(os.path.join(tmp, "plate"))
    base = dict(input_pattern=pattern, output_dir=os.path.join(tmp, "out"), crop_chunk=4, stab_radius=1,
                people_enabled=False, alpha_enabled=False)
    s = Settings(**base)
    logs = []
    Job(s, log=logs.append).run()
    # 1. new settings at their defaults: a second run with them spelled out redoes nothing
    logs.clear(); Job(Settings(**base, depth_source="vda", tracker="sam2"), log=logs.append).run()
    ran = [l for l in logs if "running..." in l]
    assert not ran, ran

    # 2. Depth Pro 2
    logs.clear(); s2 = Settings(**base, depth_source="depthpro2"); j = Job(s2, log=logs.append); j.run()
    assert "Depth Pro 2" in "\n".join(logs)
    d = np.load(j.cpath("depth", 0, "npy")); assert abs(float(d.mean()) - 3.0) < 1e-4
    print("Depth Pro 2: depth %.1f m, focal %s" % (d.mean(), j._read_done("depth").get("focal_px")))

    import OpenEXR

    # 3. DVD: relative disparity brought to MoGe's metres (fake MoGe: 4 m everywhere)
    logs.clear(); j = Job(Settings(**base, depth_source="dvd"), log=logs.append); j.run()
    import OpenEXR, Imath
    f = OpenEXR.InputFile(j.exr_path(0))
    z = np.frombuffer(f.channel("depth.Z", Imath.PixelType(Imath.PixelType.FLOAT)), np.float32)
    assert any("DVD depth brought" in l for l in logs) and abs(float(np.median(z)) - 4.0) < 0.5, np.median(z)
    print([l for l in logs if "DVD depth" in l][0], "median %.2f m" % np.median(z))
    from pta.models import dvd as DVDM2
    assert DVDM2.frame_size(2048, 1080) == (912, 480) and DVDM2.windows(150, 81, 21)[-1] == (69, 150)

    # 6. SAM 3.1 tracker not installed -> SAM 2.1 takes over
    from pta.models import tracker as TR
    import pta.models.sam2 as S2
    class FakeS2:
        def __init__(self, d, log=print): self.d = d
    S2.SAM2Video, keep = FakeS2, S2.SAM2Video
    msgs = []
    v = TR.open_video(Settings(tracker="sam3"), tmp, log=msgs.append)
    S2.SAM2Video = keep
    assert isinstance(v, FakeS2) and any("using SAM 2.1 instead" in m for m in msgs), msgs
    print(msgs[0])

    # 7. Models window: the new groups are needed only when picked
    g = {x["key"]: x for x in MC.groups(Settings())}
    assert not any(g[k]["needed"] for k in MC.NEW_KEYS)
    g = {x["key"]: x for x in MC.groups(Settings(depth_source="depthpro2", tracker="sam3"))}
    assert g["depthpro2"]["needed"] and g["tracker31"]["needed"] and not g["dvd"]["needed"] and not g["depth"]["needed"]
    g = {x["key"]: x for x in MC.groups(Settings(depth_source="dvd"))}
    assert g["dvd"]["needed"] and "dvd-wan" in MC.status(Settings(depth_source="dvd"))["dvd"]
    assert "moge_3_vitg_fp16.safetensors" in g["normals"]["files"]
    st = MC.status(Settings(depth_source="depthpro2"))
    assert "depthpro2-l" in st["depthpro2"] and "depthpro2-fov" in st["depthpro2"], st["depthpro2"]
    print("catalog OK")

    # 8. a .mov plate: turned into 16-bit PNG frames once, output next to the video
    import subprocess, imageio_ffmpeg
    from pta.io import video
    mov = os.path.join(tmp, "my shot.mov")
    imgs = [seq.read_png(os.path.join(tmp, "plate", f)) for f in sorted(os.listdir(os.path.join(tmp, "plate")))]
    for k, im in enumerate(imgs):
        seq.write_png(os.path.join(tmp, "v", "f%03d.png" % k), im)
    subprocess.check_call([imageio_ffmpeg.get_ffmpeg_exe(), "-loglevel", "error", "-y", "-framerate", "24", "-i",
                           os.path.join(tmp, "v", "f%03d.png"), "-c:v", "prores_ks", "-profile:v", "3", mov])
    steps = []
    p = video.convert(mov, progress=lambda a, b: steps.append((a, b)))
    assert p.endswith("my_shot_frames/my_shot.####.png"), p
    assert video.converted(mov) == p and steps and steps[-1][1] == N, steps
    a16 = seq.read_png(p.replace("####", "1001"))
    assert a16.dtype == np.uint16 and a16.shape == (H, W, 3), (a16.dtype, a16.shape)
    j = Job(Settings(input_pattern=mov, normals_enabled=False, depth_enabled=True, depth_source="depthpro2",
                     alpha_enabled=False, people_enabled=False), log=print)
    assert j.n == N and j.seq.numbers[0] == 1001 and os.path.dirname(j.out) == tmp, (j.n, j.out)
    j.run()
    assert os.path.isfile(j.exr_path(0))
    print("mov:", j.n, "frames ->", os.path.basename(j.exr_path(0)))
    print("OK")
finally:
    shutil.rmtree(tmp, ignore_errors=True)
