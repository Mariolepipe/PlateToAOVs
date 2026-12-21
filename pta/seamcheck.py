"""
Do the pieces of a long shot join without a jump?  python -m pta.seamcheck <aovs folder>

Reads the EXRs of a render, measures how much each pass changes from one frame to the next, and
draws it with the joins of the pieces marked (LTX alpha windows, DVD depth windows). A good blend:
no spike on the joins, the curve there looks like everywhere else. Writes seamcheck.png in the folder
and prints the worst join of each pass next to the typical frame-to-frame change.
"""

import glob
import json
import os
import re
import sys

import numpy as np


def _read(path, names):
    import OpenEXR
    with OpenEXR.File(path, separate_channels=True) as f:
        ch = f.channels()
        out = {}
        for n in names:
            if n in ch:
                a = np.asarray(ch[n].pixels, np.float32)
                out[n] = a[::4, ::4]               # a quarter is plenty for a difference
        return out


def joins(settings, n):
    """frame indices where one piece takes over from the previous one, per pass"""
    from .chunks import windows as ltx_windows, dvd_windows
    out = {}
    if settings.get("alpha_enabled") and settings.get("alpha_source") == "ltx":
        w = ltx_windows(n, settings.get("ltx_chunk", 25), settings.get("ltx_overlap", 8))
        out["A"] = [(lo, prev_hi) for (lo, _), (_, prev_hi) in zip(w[1:], w[:-1])]
    if settings.get("depth_enabled") and settings.get("depth_source") == "dvd":
        w = dvd_windows(n, settings.get("dvd_window", 81), settings.get("dvd_overlap", 21))
        out["depth.Z"] = [(lo, prev_hi) for (lo, _), (_, prev_hi) in zip(w[1:], w[:-1])]
    if settings.get("depth_enabled") and settings.get("depth_source") == "depthpro2":
        win, ov = settings.get("depthpro2_window", 16), settings.get("depthpro2_overlap", 4)
        step = max(1, win - ov)
        out["depth.Z"] = [(k, k + ov) for k in range(step, n - ov, step)]
    return out


def main(argv=None):
    argv = sys.argv[1:] if argv is None else argv
    if not argv:                                  # double-click: ask for the folder
        from PySide6 import QtWidgets
        app = QtWidgets.QApplication.instance() or QtWidgets.QApplication(sys.argv)
        d = QtWidgets.QFileDialog.getExistingDirectory(None, "The aovs_ folder of a render")
        if not d:
            print(__doc__)
            return 1
        argv = [d]
    folder = argv[0].strip().strip('"')
    if os.path.isfile(folder):                    # an EXR dropped instead of its folder: its folder
        folder = os.path.dirname(os.path.abspath(folder))
    files = sorted(glob.glob(os.path.join(folder, "*_aovs.*.exr")),
                   key=lambda p: int(re.findall(r"\.(\d+)\.exr$", p)[0]))
    if len(files) < 3:
        print("no EXRs in %s" % folder)
        return 1
    try:
        with open(os.path.join(folder, "pta_job.json")) as f:
            settings = json.load(f)
    except Exception:
        settings = {}
    num = lambda p: int(re.findall(r"\.(\d+)\.exr$", p)[0])
    a, b = settings.get("first") or 0, settings.get("last") or 0     # this render's range (0 = whole plate)
    files = [p for p in files if (not a or num(p) >= a) and (not b or num(p) <= b)]
    # older EXRs of another render can sit in the same folder: keep the newest run of files only
    if files:
        newest = max(os.path.getmtime(p) for p in files)
        files = [p for p in files if newest - os.path.getmtime(p) < 6 * 3600]
    n = len(files)
    if n < 3:
        print("fewer than 3 EXRs of this render in %s" % folder)
        return 1
    cuts = joins(settings, n)
    layers = sorted(set(["A", "depth.Z"]) | set(cuts))
    prev, diff = None, {k: [] for k in layers}
    for i, p in enumerate(files):
        cur = _read(p, layers)
        for k in layers:
            if prev is not None and k in cur and k in prev:
                a, b = cur[k], prev[k]
                if k.startswith("depth"):
                    # relative change, median over the pixels, the far 10% (sky, holes) left out:
                    # they swing a lot from frame to frame without being a visible jump
                    ok = (a > 0) & (b > 0) & np.isfinite(a) & np.isfinite(b)
                    if ok.sum() > 100:
                        far = np.percentile(b[ok], 90)
                        ok &= b <= far
                    d = np.abs(a[ok] - b[ok]) / np.maximum(b[ok], 1e-3)
                    diff[k].append(100.0 * float(np.median(d)) if d.size else np.nan)     # in %
                else:
                    diff[k].append(float(np.mean(np.abs(a - b))))
            elif prev is not None:
                diff[k].append(np.nan)
        prev = cur
        if (i + 1) % 10 == 0 or i + 1 == n:
            print("\r  reading %d / %d" % (i + 1, n), end="", flush=True)
    print()
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    shown = [k for k in layers if k in cuts and diff[k] and np.isfinite(diff[k]).any()]
    if not shown:
        print("no pass of this render was cut into pieces: nothing to check.\n"
              "  (pieces happen with Alpha = Foreground (LTX), Depth = DVD or Depth Pro 2, on shots longer\n"
              "  than one piece; pick GPU memory = 8 GB in Advanced settings to get many pieces on a short shot)")
        return 1
    fig, axes = plt.subplots(len(shown), 1, figsize=(12, 3.2 * len(shown)), squeeze=False)
    for ax, k in zip(axes[:, 0], shown):
        d = np.array(diff[k])
        x = np.arange(1, n)
        ax.plot(x, d, color="#0a84ff", lw=1.4)
        on_join = np.zeros(len(d), bool)          # d[j] = change from frame j to j+1
        for lo, hi in cuts.get(k, []):
            ax.axvspan(lo, hi, color="#ff9f0a", alpha=0.18, lw=0)
            on_join[max(0, lo - 1):min(len(d), hi)] = True
        away = d[~on_join & np.isfinite(d)]
        typical = float(np.median(away)) if away.size >= 3 else float(np.nanmedian(d))
        worst = float(np.nanmax(d[on_join])) if on_join.any() and np.isfinite(d[on_join]).any() else None
        joined = float(np.nanmedian(d[on_join])) if on_join.any() and np.isfinite(d[on_join]).any() else None
        ax.axhline(typical, color="#8e8e93", lw=0.8, ls="--")
        ax.set_title("%s: change from the frame before (orange = pieces blended together)" % k, fontsize=10, loc="left")
        ax.set_xlim(0, n - 1)
        ax.set_ylabel("median change (%)" if k.startswith("depth") else "mean change")
        ax.grid(alpha=0.2)
        if worst is None:
            verdict = "no joins for this pass (one piece, or not a chunked model)"
        elif away.size < 3:
            verdict = ("joins everywhere (pieces of %s frames): nothing to compare them with; pick a bigger "
                       "GPU memory to test" % "few")
        else:
            # the worst join against the biggest move of the rest of the shot: a model
            # that flickers anyway is not blamed on the joins, a jump only at a join stands out
            ref = max(float(np.max(away)), 1e-9)
            r = worst / ref
            verdict = ("worst join %.2fx the biggest change elsewhere: %s" %
                       (r, "OK, no visible jump" if r < 1.6 else "check these frames" if r < 2.5 else "visible jump"))
        print("  %-8s typical %.4f   %s" % (k, typical, verdict))
    axes[-1, 0].set_xlabel("frame (0 = first of the render)")
    fig.tight_layout()
    out = os.path.join(folder, "seamcheck.png")
    fig.savefig(out, dpi=110)
    print("  graph: %s" % out)
    return 0


if __name__ == "__main__":
    try:
        sys.exit(main())
    except Exception:
        import traceback
        traceback.print_exc()
        print("\nseamcheck failed: send this text.")
        sys.exit(1)
