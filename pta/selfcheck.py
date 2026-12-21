"""
Last step of setup.bat: is this Python environment able to run PlateToAOVs?
python -m pta.selfcheck  ->  one line per part, exit code 1 if something is broken.
"""

import os
import sys
import tempfile

os.environ.setdefault("OPENCV_IO_ENABLE_OPENEXR", "1")
bad = []


def check(name, fn):
    try:
        print("  OK    %-10s %s" % (name, fn() or ""))
    except Exception as e:
        bad.append(name)
        print("  FAIL  %-10s %s" % (name, str(e).splitlines()[0][:150] if str(e) else e.__class__.__name__))


def _torch():
    import torch
    if not torch.cuda.is_available():
        raise RuntimeError("torch %s has no CUDA: the GPU is not used (setup.bat installs the CUDA build)"
                           % torch.__version__)
    return "%s, %s" % (torch.__version__, torch.cuda.get_device_name(0))


def _exr():
    import numpy as np
    import cv2
    from .io.exr_writer import write_exr, HALF
    from .io import sequence as seq
    if int(cv2.__version__.split(".")[0]) >= 5:
        raise RuntimeError("OpenCV %s cannot read EXR: setup.bat installs a 4.x" % cv2.__version__)
    p = os.path.join(tempfile.mkdtemp(), "check.exr")
    a = np.linspace(0, 1, 64 * 32, dtype=np.float32).reshape(32, 64)
    write_exr(p, {"R": (a, HALF), "G": (a, HALF), "B": (a, HALF)})
    img = seq.read_float(p)
    if img.shape != (32, 64, 3) or abs(float(img[..., 1].mean()) - float(a.mean())) > 1e-2:
        raise RuntimeError("an EXR written by PTA does not read back")
    return "OpenCV %s reads EXR" % cv2.__version__


def _openexr():
    import OpenEXR
    return "OpenEXR %s" % getattr(OpenEXR, "__version__", "")


def _qt():
    import PySide6
    return "PySide6 %s" % PySide6.__version__


def main():
    from . import __version__
    print("PlateToAOVs %s, Python %s" % (__version__, sys.version.split()[0]))
    check("GPU", _torch)
    check("EXR", _exr)
    check("OpenEXR", _openexr)
    check("Interface", _qt)
    if bad:
        print("\nNot ready: %s. Close the app, run setup.bat again; if it stays, send this text." % ", ".join(bad))
        return 1
    print("\nReady.")
    return 0


if __name__ == "__main__":
    sys.exit(main())
