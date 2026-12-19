"""Player/ball detection and team assignment on a single broadcast frame."""
from __future__ import annotations

import os
import threading
from dataclasses import dataclass, field
from pathlib import Path

import cv2
import numpy as np

PERSON, BALL = 0, 32  # COCO class ids
MODELS_DIR = Path(__file__).resolve().parent.parent / "models"
DEFAULT_WEIGHTS = os.environ.get("TACTICVIEW_YOLO", "yolo11m.pt")


@dataclass
class Detection:
    box: tuple[float, float, float, float]  # x1, y1, x2, y2 in image px
    conf: float
    team: str = "A"                         # "A", "B" or "O" (referee / keeper / unknown)
    color: tuple[int, int, int] = (200, 200, 200)  # jersey colour, BGR
    id: str = ""

    @property
    def foot(self) -> tuple[float, float]:
        x1, _, x2, y2 = self.box
        return ((x1 + x2) / 2, y2)

    @property
    def height(self) -> float:
        return self.box[3] - self.box[1]


@dataclass
class FrameDetections:
    players: list[Detection]
    ball: tuple[float, float] | None  # ground contact point, image px
    team_colors: dict[str, tuple[int, int, int]] = field(default_factory=dict)
    pitch_hull: np.ndarray | None = None
    size: tuple[int, int] = (0, 0)  # w, h


class Detector:
    """Lazy, thread-safe wrapper around a YOLO model."""

    def __init__(self, weights: str = DEFAULT_WEIGHTS):
        self.weights = weights
        self._model = None
        self._lock = threading.RLock()

    def load(self):
        with self._lock:
            if self._model is None:
                from ultralytics import YOLO

                MODELS_DIR.mkdir(exist_ok=True)
                path = Path(self.weights)
                if not path.is_absolute():
                    path = MODELS_DIR / path.name
                self._model = YOLO(str(path))
        return self._model

    @staticmethod
    def _device() -> str:
        try:
            import torch

            if torch.backends.mps.is_available():
                return "mps"
            if torch.cuda.is_available():
                return "cuda"
        except Exception:
            pass
        return "cpu"

    def detect(self, frame_bgr: np.ndarray) -> FrameDetections:
        model = self.load()
        h, w = frame_bgr.shape[:2]
        with self._lock:  # one inference at a time on the shared model
            res = model.predict(
                frame_bgr,
                imgsz=1280,
                conf=0.12,
                classes=[PERSON, BALL],
                device=self._device(),
                verbose=False,
            )[0]
        boxes = res.boxes.xyxy.cpu().numpy() if res.boxes is not None else np.zeros((0, 4))
        cls = res.boxes.cls.cpu().numpy().astype(int) if res.boxes is not None else np.zeros(0, int)
        conf = res.boxes.conf.cpu().numpy() if res.boxes is not None else np.zeros(0)

        hull = pitch_hull(frame_bgr)
        players: list[Detection] = []
        balls: list[tuple[float, tuple[float, float]]] = []
        for b, c, p in zip(boxes, cls, conf):
            x1, y1, x2, y2 = map(float, b)
            if c == PERSON and p >= 0.25:
                d = Detection((x1, y1, x2, y2), float(p))
                if hull is None or _inside(hull, d.foot, tol=0.02 * w):
                    players.append(d)
            elif c == BALL:
                ground = ((x1 + x2) / 2, y2)  # where the ball meets the grass, comparable to players' feet
                if hull is None or _inside(hull, ground, tol=0.02 * w):
                    balls.append((float(p), ground))

        players = _drop_outsized(players)
        team_colors = assign_teams(frame_bgr, players)
        assign_ids(players)
        ball = max(balls)[1] if balls else None
        return FrameDetections(players, ball, team_colors, hull, (w, h))


def pitch_hull(frame_bgr: np.ndarray) -> np.ndarray | None:
    """Convex hull of the largest grass-coloured region, or None if there isn't a clear one."""
    hsv = cv2.cvtColor(frame_bgr, cv2.COLOR_BGR2HSV)
    mask = cv2.inRange(hsv, (32, 40, 40), (90, 255, 255))
    k = max(3, frame_bgr.shape[1] // 160) | 1
    mask = cv2.morphologyEx(mask, cv2.MORPH_CLOSE, np.ones((k, k), np.uint8), iterations=2)
    contours, _ = cv2.findContours(mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    if not contours:
        return None
    big = max(contours, key=cv2.contourArea)
    if cv2.contourArea(big) < 0.15 * mask.size:
        return None  # close-up or non-football image: don't filter
    return cv2.convexHull(big)


def _inside(hull: np.ndarray, pt: tuple[float, float], tol: float) -> bool:
    return cv2.pointPolygonTest(hull, (float(pt[0]), float(pt[1])), True) >= -tol


def _drop_outsized(players: list[Detection]) -> list[Detection]:
    """Remove boxes far bigger than typical (crowd close-ups, overlays, merged boxes)."""
    if len(players) < 5:
        return players
    med = float(np.median([p.height for p in players]))
    return [p for p in players if p.height <= 3.0 * med]


def jersey_color(frame_bgr: np.ndarray, box) -> np.ndarray | None:
    """Median colour of the shirt area, ignoring grass and very dark/bright pixels."""
    x1, y1, x2, y2 = box
    bw, bh = x2 - x1, y2 - y1
    cx1, cx2 = int(x1 + 0.25 * bw), int(x2 - 0.25 * bw)
    cy1, cy2 = int(y1 + 0.15 * bh), int(y1 + 0.5 * bh)
    H, W = frame_bgr.shape[:2]
    cx1, cx2 = max(0, cx1), min(W, max(cx1 + 1, cx2))
    cy1, cy2 = max(0, cy1), min(H, max(cy1 + 1, cy2))
    crop = frame_bgr[cy1:cy2, cx1:cx2]
    if crop.size == 0:
        return None
    hsv = cv2.cvtColor(crop, cv2.COLOR_BGR2HSV).reshape(-1, 3)
    px = crop.reshape(-1, 3)
    grass = (hsv[:, 0] >= 32) & (hsv[:, 0] <= 90) & (hsv[:, 1] >= 40)
    keep = ~grass
    if keep.sum() < 4:
        keep = np.ones(len(px), bool)
    return np.median(px[keep], axis=0)


def assign_teams(frame_bgr: np.ndarray, players: list[Detection]) -> dict[str, tuple[int, int, int]]:
    """Split players into two teams by shirt colour; colour outliers become "O"."""
    feats, idx = [], []
    for i, p in enumerate(players):
        c = jersey_color(frame_bgr, p.box)
        if c is not None:
            p.color = tuple(int(v) for v in c)
            lab = cv2.cvtColor(np.uint8([[c]]), cv2.COLOR_BGR2LAB)[0, 0].astype(float)
            feats.append(lab)
            idx.append(i)
    if len(feats) < 4:
        for p in players:
            p.team = "A"
        return {"A": players[0].color} if players else {}

    from sklearn.cluster import KMeans

    X = np.array(feats)
    km = KMeans(n_clusters=2, n_init=10, random_state=0).fit(X)
    labels, centres = km.labels_, km.cluster_centers_
    dist = np.linalg.norm(X - centres[labels], axis=1)
    cut = max(25.0, 2.5 * float(np.median(dist)))

    # Larger cluster is "A" so labels are stable between captures of the same match.
    order = np.argsort([-np.sum(labels == k) for k in range(2)])
    name = {int(order[0]): "A", int(order[1]): "B"}
    for j, i in enumerate(idx):
        players[i].team = "O" if dist[j] > cut else name[int(labels[j])]

    colors = {}
    for k, n in name.items():
        bgr = cv2.cvtColor(np.uint8([[centres[k]]]), cv2.COLOR_LAB2BGR)[0, 0]
        colors[n] = tuple(int(v) for v in bgr)
    return colors


def assign_ids(players: list[Detection]) -> None:
    """Label players A1, A2, ... left to right within each team."""
    for team in ("A", "B", "O"):
        members = sorted((p for p in players if p.team == team), key=lambda p: p.foot[0])
        for n, p in enumerate(members, 1):
            p.id = f"{team}{n}"
