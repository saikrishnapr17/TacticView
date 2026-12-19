"""Live mode: keep the last few seconds of the screen in memory so a paused moment can be replayed.

Frames are grabbed with mss on a background thread, JPEG-compressed, and kept in a ring
buffer (about 200 KB a frame). Nothing is written to disk.
"""
from __future__ import annotations

import os
import threading
import time
from collections import deque
from dataclasses import dataclass

import cv2
import numpy as np

FPS = float(os.environ.get("TACTICVIEW_LIVE_FPS", "6"))
BUFFER_S = float(os.environ.get("TACTICVIEW_LIVE_BUFFER", "12"))
CLIP_S = float(os.environ.get("TACTICVIEW_CLIP_SECONDS", "6"))


@dataclass
class Clip:
    frames: list[np.ndarray]  # BGR, oldest first
    times: list[float]        # seconds, relative to the first frame
    fps: float

    @property
    def duration(self) -> float:
        return self.times[-1] - self.times[0] if len(self.times) > 1 else 0.0


class ScreenRecorder:
    def __init__(self, fps: float = FPS, buffer_s: float = BUFFER_S):
        self.fps = fps
        self._buf: deque[tuple[float, tuple[int, int, int, int], bytes]] = deque(maxlen=int(fps * buffer_s))
        self._lock = threading.Lock()
        self._running = threading.Event()
        self._paused = threading.Event()
        self._thread: threading.Thread | None = None
        self.region: tuple[int, int, int, int] | None = None  # left, top, width, height (points)
        self.error: str | None = None

    @property
    def running(self) -> bool:
        return self._running.is_set()

    def start(self) -> None:
        if self.running:
            return
        self._running.set()
        self._paused.clear()
        self._thread = threading.Thread(target=self._loop, daemon=True, name="tacticview-recorder")
        self._thread.start()

    def stop(self) -> None:
        self._running.clear()
        with self._lock:
            self._buf.clear()

    def pause(self, paused: bool) -> None:
        """Stop grabbing while TacticView's own overlay is on screen."""
        (self._paused.set if paused else self._paused.clear)()

    def _loop(self) -> None:
        import mss

        period = 1.0 / self.fps
        try:
            sct = mss.MSS() if hasattr(mss, "MSS") else mss.mss()
        except Exception as e:
            self.error = str(e)
            self._running.clear()
            return
        with sct:
            while self._running.is_set():
                t0 = time.monotonic()
                region = self.region
                if region is not None and not self._paused.is_set():
                    try:
                        left, top, w, h = region
                        shot = sct.grab({"left": left, "top": top, "width": w, "height": h})
                        frame = cv2.cvtColor(np.asarray(shot), cv2.COLOR_BGRA2BGR)
                        ok, jpg = cv2.imencode(".jpg", frame, [cv2.IMWRITE_JPEG_QUALITY, 85])
                        if ok:
                            with self._lock:
                                self._buf.append((t0, region, jpg.tobytes()))
                    except Exception as e:
                        self.error = str(e)
                time.sleep(max(0.0, period - (time.monotonic() - t0)))

    def clip(self, region: tuple[int, int, int, int], seconds: float = CLIP_S) -> Clip | None:
        """The last `seconds` of motion on `region`, ending where the video was paused."""
        with self._lock:
            items = [(t, jpg) for t, r, jpg in self._buf if r == region]
        if len(items) < 3:
            return None
        frames = [cv2.imdecode(np.frombuffer(j, np.uint8), cv2.IMREAD_COLOR) for _, j in items]
        times = [t for t, _ in items]
        frames, times = trim_static_tail(frames, times)
        frames, times = after_last_cut(frames, times)
        start = times[-1] - seconds
        keep = [i for i, t in enumerate(times) if t >= start]
        if len(keep) < 3:
            return None
        frames = [frames[i] for i in keep]
        times = [times[i] - times[keep[0]] for i in keep]
        return Clip(frames, times, self.fps)


def clip_from_file(path: str, end_s: float, seconds: float = CLIP_S, fps: float = FPS) -> Clip | None:
    """The `seconds` before `end_s` of a video file, sampled like Live mode, cut at the last camera change."""
    cap = cv2.VideoCapture(path)
    if not cap.isOpened():
        return None
    src_fps = cap.get(cv2.CAP_PROP_FPS) or 30.0
    start_s = max(0.0, end_s - seconds)
    cap.set(cv2.CAP_PROP_POS_MSEC, start_s * 1000)
    frames, times = [], []
    i = int(round(start_s * src_fps))
    while True:
        ok, frame = cap.read()
        if not ok:
            break
        t = i / src_fps
        i += 1
        if t > end_s:
            break
        if t >= start_s and (not times or t - times[-1] >= 1 / fps - 1e-3):
            frames.append(frame)
            times.append(t)
    cap.release()
    if len(frames) < 3:
        return None
    frames, times = after_last_cut(frames, times)
    return Clip(frames, [t - times[0] for t in times], fps)


def _small_gray(frame: np.ndarray) -> np.ndarray:
    return cv2.cvtColor(cv2.resize(frame, (160, 90), interpolation=cv2.INTER_AREA), cv2.COLOR_BGR2GRAY)


def trim_static_tail(frames, times, threshold: float = 1.5):
    """Drop the frames recorded after the video was paused (they're all the same picture).

    Keeps the first paused frame so the clip ends on the moment the user is looking at.
    """
    if len(frames) < 2:
        return frames, times
    last = _small_gray(frames[-1]).astype(np.float32)
    end = len(frames)
    while end > 1 and float(np.mean(np.abs(_small_gray(frames[end - 2]).astype(np.float32) - last))) < threshold:
        end -= 1
    return frames[:end], times[:end]


def _gray(frame: np.ndarray) -> np.ndarray:
    return cv2.cvtColor(cv2.resize(frame, (64, 36), interpolation=cv2.INTER_AREA), cv2.COLOR_BGR2GRAY).astype(np.float32)


def cut_scores(frames) -> list[float]:
    """Colour-histogram change between consecutive frames (0 = identical, 1 = completely different)."""
    hists = []
    for f in frames:
        hsv = cv2.cvtColor(cv2.resize(f, (160, 90)), cv2.COLOR_BGR2HSV)
        h = cv2.calcHist([hsv], [0, 1], None, [16, 8], [0, 180, 0, 256])
        hists.append(cv2.normalize(h, h).flatten())
    return [cv2.compareHist(hists[i - 1], hists[i], cv2.HISTCMP_BHATTACHARYYA) for i in range(1, len(frames))]


def continuity_scores(frames, gap: int = 1) -> list[float]:
    """How well the middle of frame i-gap is found in frame i, allowing for camera pans (1 = same shot).

    Entry k describes frame k + gap.
    """
    grays = [_gray(f) for f in frames]
    out = []
    for i in range(gap, len(grays)):
        res = cv2.matchTemplate(grays[i], grays[i - gap][6:30, 12:52], cv2.TM_CCOEFF_NORMED)
        out.append(float(res.max()))
    return out


def _runs_end(flags: list[bool], offset: int, min_run: int) -> list[int]:
    """Frame index just after each run of at least `min_run` consecutive True flags."""
    starts, run = [], 0
    for k, flag in enumerate(flags):
        if flag:
            run += 1
        else:
            if run >= min_run:
                starts.append(k + offset)
            run = 0
    # A run still going at the very end is ignored: the paused frame belongs to the shot before it.
    return starts


def shot_boundaries(frames, hist_floor: float = 0.27, spike: float = 3.0, hard: float = 0.5,
                    soft: float = 0.72, wide: float = 0.55, min_run: int = 2) -> tuple[list[int], list[int]]:
    """Indices where a new shot may begin, as (hard, soft).

    Signals, each calibrated on real footage at 6 fps:
    - hard cuts: a colour jump well above the clip's normal level (ordinary frames 0.05-0.16,
      cuts 0.3-0.97), or a frame whose content can't be found in the previous one at all;
    - soft, from fast transitions: consecutive frames where the pan-tolerant match stays poor
      (< 0.72; continuous play stays above ~0.85);
    - soft, from dissolves: frames half a second apart that no longer match (< 0.55; continuous
      play 0.6-0.98). Someone walking right past the camera looks the same, which is why these
      are only "soft".
    """
    if len(frames) < 3:
        return [], []
    hist = cut_scores(frames)
    near = continuity_scores(frames, 1)
    limit = max(hist_floor, spike * float(np.median(hist)))
    hard_starts = {i for i, (h, c) in enumerate(zip(hist, near), 1) if h > limit or c < hard}
    soft_starts = set(_runs_end([c < soft for c in near], 1, min_run)) - hard_starts
    if len(frames) > 4:
        gap = 3
        for w in _runs_end([c < wide for c in continuity_scores(frames, gap)], gap, min_run):
            # Frames half a second apart also straddle an ordinary cut; that cut is already counted.
            if not any(w - gap - 1 <= st <= w for st in hard_starts | soft_starts):
                soft_starts.add(w)
    return sorted(hard_starts), sorted(soft_starts)


def shot_starts(frames, **kw) -> list[int]:
    hard, soft = shot_boundaries(frames, **kw)
    return sorted(set(hard) | set(soft))


def after_last_cut(frames, times, min_seconds: float = 2.0):
    """Keep only frames after the last camera change.

    Hard cuts always split. A soft boundary (dissolve, view blocked, very fast move) splits only
    if at least `min_seconds` of footage would be left; otherwise the clip reaches back to the
    last hard cut, since a little ambiguity beats almost no footage.
    """
    hard, soft = shot_boundaries(frames)
    last_hard = hard[-1] if hard else 0
    start = max([last_hard] + soft)
    if start != last_hard and times[-1] - times[start] < min_seconds:
        start = last_hard
    return frames[start:], times[start:]
