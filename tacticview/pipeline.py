"""One captured moment: detect once, then analyse and explain any number of zones on it.

A capture is a still frame, plus (in Live mode) a short clip of the seconds before it.
"""
from __future__ import annotations

import threading
from typing import Callable

import numpy as np

from . import explain as explain_mod
from . import scene as scene_mod
from .recorder import Clip
from .vision import Detector, FrameDetections, assign_ids

_detector: Detector | None = None


def detector() -> Detector:
    global _detector
    if _detector is None:
        _detector = Detector()
    return _detector


class Capture:
    def __init__(self, frame_bgr: np.ndarray, clip_source: Callable[[], Clip | None] | None = None):
        self.frame = frame_bgr
        self.det: FrameDetections | None = None
        self.ball_override: tuple[float, float] | None = None
        self._lock = threading.Lock()
        self._clip_source = clip_source
        self._clip: Clip | None = None
        self._clip_loaded = False

    @property
    def live(self) -> bool:
        return self._clip_source is not None

    def clip(self) -> Clip | None:
        with self._lock:
            if not self._clip_loaded:
                self._clip = self._clip_source() if self._clip_source else None
                self._clip_loaded = True
        return self._clip

    def detect(self) -> FrameDetections:
        with self._lock:  # the prefetch thread and the analysis thread may both ask
            if self.det is None:
                self.det = detector().detect(self.frame)
        return self.det

    def set_team(self, pid: str, team: str) -> None:
        for p in self.detect().players:
            if p.id == pid:
                p.team = team
        assign_ids(self.det.players)

    def analyze(self, zone: np.ndarray | None) -> dict:
        return scene_mod.analyze(self.detect(), zone, self.ball_override)

    def explain(self, zone: np.ndarray | None, scene: dict, question: str | None = None) -> dict:
        det = self.detect()
        if self.ball_override is not None:
            det = FrameDetections(det.players, self.ball_override, det.team_colors, det.pitch_hull, det.size)
        return explain_mod.explain(self.frame, det, zone, scene, question)

    def explain_moment(self, zone: np.ndarray | None, scene: dict, question: str | None = None,
                       progress: Callable[[str], None] = lambda _: None) -> dict:
        """Video model on the recent clip when there is one; otherwise (or if it fails) the still frame."""
        note = ""
        if self.live:
            clip = self.clip()
            from . import video_explain

            if clip is None:
                note = "Live mode had no recent footage of this screen, so this reads the paused frame only."
            elif not video_explain.available():
                note = f"{video_explain.MODEL_ID} isn't downloaded, so this reads the paused frame only."
            else:
                h, w = self.frame.shape[:2]
                zone_norm = None if zone is None else np.asarray(zone, float) / [w, h]
                progress(f"Watching the last {clip.duration:.1f} s…")
                try:
                    return video_explain.explain_clip(clip, zone_norm, scene, question)
                except Exception as e:  # fall back to the still frame
                    note = f"Video reading failed ({e}); this reads the paused frame only."
        progress(f"Reading the paused frame with {explain_mod.VISION_MODEL}…")
        out = self.explain(zone, scene, question)
        if note:
            out["confidence_note"] = f"{note} {out.get('confidence_note', '')}".strip()
        return out
