"""Tactical facts about a captured frame and the zone the user drew.

Everything works in image space. Distances in metres are rough: the scale comes
from how tall players appear (about 1.8 m) at each height in the frame, and
up/down distances on screen are stretched by a fixed factor to allow for the
broadcast camera looking down the pitch at an angle.
"""
from __future__ import annotations

import math

import cv2
import numpy as np

from .vision import Detection, FrameDetections

PLAYER_HEIGHT_M = 1.8
DEPTH_FACTOR = 3.0        # screen-vertical distances cover more ground than horizontal ones
CARRIER_MAX_M = 2.5       # ball within this of a player's feet = that player has it
PRESSURE_RADIUS_M = 5.0
LANE_BLOCK_M = 1.5        # opponent this close to a passing line blocks it


class Metric:
    """Approximate pixel -> metre conversion fitted from player box heights."""

    def __init__(self, players: list[Detection], frame_h: int):
        ys = np.array([p.foot[1] for p in players], float)
        hs = np.array([p.height for p in players], float)
        self.a, self.b = 0.0, float(np.median(hs)) if len(hs) else max(frame_h / 12, 1.0)
        if len(hs) >= 4 and np.ptp(ys) > frame_h * 0.1:
            a, b = np.polyfit(ys, hs, 1)
            if a > 0:  # players further down the screen (closer to camera) look taller
                self.a, self.b = float(a), float(b)

    def m_per_px(self, y: float) -> float:
        h = max(self.a * y + self.b, 4.0)
        return PLAYER_HEIGHT_M / h

    def dist(self, p, q) -> float:
        s = self.m_per_px((p[1] + q[1]) / 2)
        dx, dy = (p[0] - q[0]) * s, (p[1] - q[1]) * s * DEPTH_FACTOR
        return math.hypot(dx, dy)


def _seg_dist(p, a, b) -> tuple[float, float]:
    """Distance from p to segment ab (px) and the projection parameter t in [0, 1]."""
    p, a, b = (np.asarray(v, float) for v in (p, a, b))
    ab = b - a
    denom = float(ab @ ab) or 1e-9
    t = float(np.clip((p - a) @ ab / denom, 0, 1))
    return float(np.linalg.norm(p - (a + t * ab))), t


def in_polygon(poly: np.ndarray | None, pt) -> bool:
    if poly is None:
        return True
    return cv2.pointPolygonTest(poly.astype(np.float32), (float(pt[0]), float(pt[1])), False) >= 0


def _hex(bgr) -> str:
    b, g, r = (int(v) for v in bgr)
    return f"#{r:02x}{g:02x}{b:02x}"


def analyze(det: FrameDetections, zone: np.ndarray | None, ball_override=None) -> dict:
    """zone: polygon (N x 2, image px) or None for the whole frame."""
    players = det.players
    w, h = det.size
    metric = Metric(players, h)
    ball = tuple(ball_override) if ball_override is not None else det.ball
    zone_poly = None if zone is None or len(zone) < 3 else np.asarray(zone, float)

    def m(p, q) -> float:
        return round(metric.dist(p, q), 1)

    rows = []
    for p in players:
        mates = [q for q in players if q.team == p.team and q is not p and p.team != "O"]
        opps = [q for q in players if q.team in ("A", "B") and q.team != p.team and p.team != "O"]
        near_opp = min(opps, key=lambda q: metric.dist(p.foot, q.foot), default=None)
        near_mate = min(mates, key=lambda q: metric.dist(p.foot, q.foot), default=None)
        rows.append({
            "id": p.id,
            "team": p.team,
            "foot": [round(p.foot[0]), round(p.foot[1])],
            "in_zone": in_polygon(zone_poly, p.foot),
            "nearest_opponent": {"id": near_opp.id, "m": m(p.foot, near_opp.foot)} if near_opp else None,
            "nearest_teammate": {"id": near_mate.id, "m": m(p.foot, near_mate.foot)} if near_mate else None,
        })

    # Possession: the outfield player whose feet are closest to the ball.
    possession, carrier = None, None
    if ball is not None:
        cands = [p for p in players if p.team in ("A", "B")]
        if cands:
            c = min(cands, key=lambda p: metric.dist(p.foot, ball))
            d = metric.dist(c.foot, ball)
            if d <= CARRIER_MAX_M * 2:
                carrier = c
                possession = {
                    "team": c.team,
                    "carrier": c.id,
                    "confidence": "high" if d <= CARRIER_MAX_M else "medium",
                }

    carrier_info = None
    if carrier is not None:
        opps = [q for q in players if q.team in ("A", "B") and q.team != carrier.team]
        mates = [q for q in players if q.team == carrier.team and q is not carrier]
        dists = sorted((metric.dist(carrier.foot, q.foot), q.id) for q in opps)
        options = []
        for mate in sorted(mates, key=lambda q: metric.dist(carrier.foot, q.foot)):
            blockers = []
            for o in opps:
                dpx, t = _seg_dist(o.foot, carrier.foot, mate.foot)
                if 0.05 < t < 0.98 and dpx * metric.m_per_px(o.foot[1]) <= LANE_BLOCK_M:
                    blockers.append(o.id)
            options.append({
                "id": mate.id,
                "m": m(carrier.foot, mate.foot),
                "lane": "blocked" if blockers else "open",
                "blocked_by": blockers,
                "in_zone": in_polygon(zone_poly, mate.foot),
            })
        carrier_info = {
            "id": carrier.id,
            "nearest_opponent": {"id": dists[0][1], "m": round(dists[0][0], 1)} if dists else None,
            "opponents_within_5m": sum(1 for d, _ in dists if d <= PRESSURE_RADIUS_M),
            "options": options[:8],
        }

    zone_players = [p for p in players if in_polygon(zone_poly, p.foot)]
    counts = {t: sum(1 for p in zone_players if p.team == t) for t in ("A", "B", "O")}
    diff = counts["A"] - counts["B"]
    overload = "even" if diff == 0 else (f"A +{diff}" if diff > 0 else f"B +{-diff}")

    defending = None
    if possession:
        defending = "B" if possession["team"] == "A" else "A"
    gap_teams = [defending] if defending else ["A", "B"]
    gaps = []
    for t in gap_teams:
        line = sorted((p for p in zone_players if p.team == t), key=lambda p: p.foot[0])
        for p, q in zip(line, line[1:]):
            gaps.append({"team": t, "between": [p.id, q.id], "m": m(p.foot, q.foot)})
    gaps.sort(key=lambda g: -g["m"])

    zone_info = {
        "whole_frame": zone_poly is None,
        "share_of_frame": round(
            (cv2.contourArea(zone_poly.astype(np.float32)) / (w * h)) if zone_poly is not None and w and h else 1.0, 2
        ),
        "players": [p.id for p in zone_players],
        "counts": counts,
        "overload": overload,
        "ball_in_zone": bool(ball is not None and in_polygon(zone_poly, ball)),
        "biggest_gaps": gaps[:4],
    }

    teams = {
        t: {"count": sum(1 for p in players if p.team == t),
            "shirt": _hex(det.team_colors[t]) if t in det.team_colors else None}
        for t in ("A", "B", "O")
    }

    return {
        "frame": {"w": w, "h": h},
        "teams": teams,
        "players": rows,
        "ball": {"x": round(ball[0]), "y": round(ball[1]),
                 "source": "manual" if ball_override is not None else "detected"} if ball is not None else None,
        "possession": possession,
        "attacking_team": possession["team"] if possession else None,
        "defending_team": defending,
        "carrier": carrier_info,
        "zone": zone_info,
        "notes": [
            "Only players visible in the frame are counted.",
            "Distances are rough estimates from player size on screen, not measured.",
            "Team O means referee, goalkeeper or a shirt colour that didn't match either team.",
        ],
    }


def player_tooltip(scene: dict, pid: str) -> str:
    """Short hover text for one player."""
    row = next((r for r in scene["players"] if r["id"] == pid), None)
    if row is None:
        return pid
    team_name = {"A": "Team A", "B": "Team B", "O": "Other (ref/keeper?)"}[row["team"]]
    lines = [f"<b>{pid}</b> · {team_name}"]
    poss = scene.get("possession")
    if poss and poss["carrier"] == pid:
        c = scene["carrier"]
        lines.append("On the ball")
        if c["nearest_opponent"]:
            lines.append(f"Nearest opponent {c['nearest_opponent']['id']} ≈ {c['nearest_opponent']['m']} m")
        lines.append(f"Opponents within 5 m: {c['opponents_within_5m']}")
        open_opts = [o["id"] for o in c["options"] if o["lane"] == "open"]
        lines.append("Open passes: " + (", ".join(open_opts) if open_opts else "none"))
    else:
        if row["nearest_opponent"]:
            o = row["nearest_opponent"]
            lines.append(f"Nearest opponent {o['id']} ≈ {o['m']} m")
        if poss and poss["team"] == row["team"] and scene.get("carrier"):
            opt = next((o for o in scene["carrier"]["options"] if o["id"] == pid), None)
            if opt:
                lane = "open" if opt["lane"] == "open" else f"blocked by {', '.join(opt['blocked_by'])}"
                lines.append(f"Pass from {poss['carrier']}: {lane} (≈ {opt['m']} m)")
    lines.append("In your zone" if row["in_zone"] else "Outside your zone")
    return "<br>".join(lines)
