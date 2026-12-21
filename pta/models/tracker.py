"""Which model follows the people through the shot: SAM 2.1 (default) or the SAM 3.1 multiplex tracker
(Settings.tracker = "sam3"). Both have the same calls. If SAM 3.1 cannot load (missing download,
missing access on Hugging Face, unsupported GPU...), SAM 2.1 takes over and the log says why."""


def name(s):
    return "SAM 3.1" if getattr(s, "tracker", "sam2") == "sam3" else "SAM 2.1"


def open_video(s, frames_dir, log=print):
    from . import sam2 as S2
    if getattr(s, "tracker", "sam2") == "sam3":
        try:
            from .sam31_tracker import SAM31Video
            return SAM31Video(frames_dir, log=log)
        except Exception as e:
            log("[people] SAM 3.1 tracker unavailable (%s): using SAM 2.1 instead"
                % (str(e).splitlines()[0] if str(e) else e.__class__.__name__))
    return S2.SAM2Video(frames_dir, log=log)
