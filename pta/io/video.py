"""
Video plates (.mov, .mp4, .mxf...): turned once into a 16-bit PNG sequence next to the video
(<name>_frames/<name>.1001.png ...), which the rest of the app reads like any plate. Done again only
if the video changes. ffmpeg comes from the imageio-ffmpeg package (installed on first use if missing).

    python -m pta.io.video plate.mov      convert, printing "progress d/t" lines then "pattern <path>"
"""

import json
import os
import re
import subprocess
import sys

VIDEO_EXT = (".mov", ".mp4", ".m4v", ".mxf", ".avi", ".mkv", ".webm", ".mpg", ".mpeg")
START = 1001


def is_video(path):
    return bool(path) and str(path).strip().strip('"').lower().endswith(VIDEO_EXT)


def _ffmpeg():
    try:
        import imageio_ffmpeg
    except ImportError:                      # older install: add it to the app's Python once
        cmd = [sys.executable, "-m", "uv", "pip", "install", "--python", sys.executable, "imageio-ffmpeg"]
        try:
            subprocess.check_call(cmd)
        except Exception:
            subprocess.check_call([sys.executable, "-m", "pip", "install", "imageio-ffmpeg"])
        import imageio_ffmpeg
    return imageio_ffmpeg


def _stem(path):
    return re.sub(r"[^A-Za-z0-9_-]+", "_", os.path.splitext(os.path.basename(path))[0]).strip("_") or "plate"


def frames_dir(path):
    """<video folder>/<name>_frames, or ~/PlateToAOVs_frames/<name> if that folder is read-only"""
    d = os.path.join(os.path.dirname(os.path.abspath(path)), _stem(path) + "_frames")
    try:
        os.makedirs(d, exist_ok=True)
        t = os.path.join(d, ".write_test")
        open(t, "w").close()
        os.remove(t)
        return d
    except OSError:
        d = os.path.join(os.path.expanduser("~"), "PlateToAOVs_frames", _stem(path))
        os.makedirs(d, exist_ok=True)
        return d


def pattern(path):
    return os.path.join(frames_dir(path), _stem(path) + ".####.png").replace("\\", "/")


def _stamp(path):
    st = os.stat(path)
    return {"source": os.path.abspath(path), "size": st.st_size, "mtime": int(st.st_mtime)}


def converted(path):
    """the PNG pattern if this video was already converted (and has not changed since), else None"""
    d = frames_dir(path)
    m = os.path.join(d, "_from_video.json")
    if not os.path.isfile(m):
        return None
    try:
        with open(m) as f:
            info = json.load(f)
    except (OSError, ValueError):
        return None
    want = _stamp(path)
    if all(info.get(k) == want[k] for k in ("size", "mtime")) and info.get("done"):
        return pattern(path)
    return None


def convert(path, progress=None, cancel=lambda: False, log=print):
    """-> the PNG sequence pattern (plate.####.png). progress(done, total)."""
    path = str(path).strip().strip('"')
    if not os.path.isfile(path):
        raise FileNotFoundError(path)
    have = converted(path)
    if have:
        return have
    ff = _ffmpeg()
    exe = ff.get_ffmpeg_exe()
    try:
        total = int(ff.count_frames_and_secs(path)[0])
    except Exception:
        total = 0
    d = frames_dir(path)
    stem = _stem(path)
    for f in os.listdir(d):                  # an older conversion of a changed video
        if f.startswith(stem + ".") and f.endswith(".png"):
            os.remove(os.path.join(d, f))
    log("converting %s to PNG frames in %s (%s frames)" % (os.path.basename(path), d, total or "?"))
    out = os.path.join(d, stem + ".%04d.png")
    cmd = [exe, "-hide_banner", "-loglevel", "error", "-nostdin", "-y", "-i", path, "-map", "0:v:0",
           "-fps_mode", "passthrough", "-start_number", str(START), "-pix_fmt", "rgb48be",
           "-compression_level", "1", "-progress", "pipe:1", out]
    flags = getattr(subprocess, "CREATE_NO_WINDOW", 0)
    p = subprocess.Popen(cmd, stdout=subprocess.PIPE, stderr=subprocess.PIPE, text=True, creationflags=flags)
    try:
        for line in p.stdout:
            if cancel():
                p.kill()
                raise RuntimeError("cancelled")
            if line.startswith("frame=") and progress:
                try:
                    progress(int(line.split("=")[1]), total)
                except ValueError:
                    pass
        err = p.stderr.read()
    finally:
        rc = p.wait()
    n = len([f for f in os.listdir(d) if f.startswith(stem + ".") and f.endswith(".png")])
    if rc != 0 or n == 0:
        raise RuntimeError("could not read %s with ffmpeg: %s" % (os.path.basename(path), (err or "").strip()[-400:]))
    info = dict(_stamp(path), done=True, frames=n, start=START)
    with open(os.path.join(d, "_from_video.json"), "w") as f:
        json.dump(info, f, indent=1)
    log("%d frames: %s" % (n, pattern(path)))
    return pattern(path)


def main(argv=None):
    argv = sys.argv[1:] if argv is None else argv
    try:
        p = convert(argv[0], progress=lambda a, b: print("progress %d/%d" % (a, b), flush=True),
                    log=lambda m: print(m, flush=True))
    except Exception as e:
        print("error %s" % e, flush=True)
        return 1
    print("pattern %s" % p, flush=True)
    return 0


if __name__ == "__main__":
    sys.exit(main())
