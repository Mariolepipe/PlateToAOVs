"""
Long shots through models that see a few frames at a time: pieces of a size the model takes
(8n+1 for LTX / Cosmos, 4n+1 for Wan / DVD) that share frames, cross-faded on what they share.
No torch here: the seam check uses it too.
"""

import numpy as np


def windows(n, window, overlap, rule=8):
    """[(lo, hi)]: windows of `window` frames (rule*k+1, what the model takes) sharing `overlap` frames,
    the last one ending on the last frame. Short shots: one window of the whole shot."""
    window = max(rule + 1, (int(window) - 1) // rule * rule + 1)
    if n <= window:
        return [(0, n)]
    overlap = max(0, min(int(overlap), window // 2))
    k = int(np.ceil((n - overlap) / float(window - overlap)))      # fewest windows that share >= overlap
    starts = np.round(np.linspace(0, n - window, k)).astype(int)    # spread evenly: no near-duplicate last one
    return [(int(a), int(a) + window) for a in starts]


def crossfade(lo, hi, prev_hi, i):
    """weight of the new window on frame i: 0 -> 1 across the frames it shares with the previous one"""
    if i >= prev_hi or prev_hi <= lo:
        return 1.0
    return (i - lo + 1.0) / (prev_hi - lo + 1.0)




def dvd_windows(T, size=81, overlap=21):
    """DVD's official get_window_index (same as models.dvd.windows, without torch)"""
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
