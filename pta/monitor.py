"""
CPU / RAM / GPU / VRAM / GPU temperature for the app's resource bar (like Crystools in ComfyUI).
No torch, no CUDA context in the app's process: NVML (nvidia-ml-py) reads the driver directly,
nvidia-smi is the fallback. Every value may be None when it cannot be read.
"""

import subprocess
import sys

_nvml = None


def _nvml_handle():
    global _nvml
    if _nvml is None:
        try:
            import pynvml
            pynvml.nvmlInit()
            _nvml = (pynvml, pynvml.nvmlDeviceGetHandleByIndex(0))
        except Exception:
            _nvml = False
    return _nvml or None


def _smi():
    try:
        out = subprocess.run(["nvidia-smi", "--query-gpu=utilization.gpu,memory.used,memory.total,temperature.gpu",
                              "--format=csv,noheader,nounits"], capture_output=True, text=True, timeout=2,
                             creationflags=getattr(subprocess, "CREATE_NO_WINDOW", 0)).stdout
        u, used, total, t = (float(x) for x in out.splitlines()[0].split(","))
        return u, used / 1024, total / 1024, t
    except Exception:
        return None


def read():
    """{"cpu": %, "ram": (used GB, total GB), "gpu": %, "vram": (used GB, total GB), "temp": deg C}"""
    out = {"cpu": None, "ram": None, "gpu": None, "vram": None, "temp": None}
    try:
        import psutil
        out["cpu"] = psutil.cpu_percent(interval=None)
        m = psutil.virtual_memory()
        out["ram"] = ((m.total - m.available) / 2 ** 30, m.total / 2 ** 30)
    except Exception:
        pass
    h = _nvml_handle()
    if h:
        nv, dev = h
        try:
            out["gpu"] = float(nv.nvmlDeviceGetUtilizationRates(dev).gpu)
            mem = nv.nvmlDeviceGetMemoryInfo(dev)
            out["vram"] = (mem.used / 2 ** 30, mem.total / 2 ** 30)
            out["temp"] = float(nv.nvmlDeviceGetTemperature(dev, nv.NVML_TEMPERATURE_GPU))
        except Exception:
            pass
    elif sys.platform == "win32" or h is None:
        r = _smi()
        if r:
            out["gpu"], used, total, out["temp"] = r[0], r[1], r[2], r[3]
            out["vram"] = (used, total)
    return out
