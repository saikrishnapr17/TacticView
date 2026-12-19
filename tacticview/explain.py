"""Turn scene facts (and the captured image) into a plain-language explanation with a local Ollama model."""
from __future__ import annotations

import base64
import colorsys
import json
import os

import cv2
import httpx
import numpy as np

from .vision import FrameDetections

OLLAMA_URL = os.environ.get("OLLAMA_HOST", "http://localhost:11434").rstrip("/")
VISION_MODEL = os.environ.get("TACTICVIEW_VISION_MODEL", "qwen2.5vl:7b")
TEXT_MODEL = os.environ.get("TACTICVIEW_TEXT_MODEL", "qwen2.5:7b")
TIMEOUT_S = float(os.environ.get("TACTICVIEW_LLM_TIMEOUT", "240"))

SCHEMA = {
    "type": "object",
    "properties": {
        "headline": {"type": "string"},
        "whats_happening": {"type": "string"},
        "key_points": {
            "type": "array",
            "items": {
                "type": "object",
                "properties": {"title": {"type": "string"}, "detail": {"type": "string"}},
                "required": ["title", "detail"],
            },
        },
        "what_next": {"type": "string"},
        "confidence_note": {"type": "string"},
    },
    "required": ["headline", "whats_happening", "key_points", "what_next", "confidence_note"],
}

SYSTEM = """You are TacticView, a football (soccer) analyst. Someone paused a match video and drew a zone on the frame. Explain, in plain language a fan or amateur coach understands, what is happening tactically in that zone at this moment.

You get computed facts as JSON, and sometimes the image itself. Players are labelled by team and number (A1, B3, ...), left to right on screen. Teams are identified only by shirt colour: refer to them as "the <colour> team". You don't know player names, real positions or the score; don't invent them. Don't assume players' gender: use their label or "they". "O" players are referees, goalkeepers or unclassified.

How to reason:
- attacking_team has the ball and is trying to progress or score; defending_team is trying to win it back. Never describe the team in possession as defending.
- Ground every claim in the facts or what is clearly visible. Distances are rough estimates; say "about".
- Focus on the drawn zone, but use the rest of the frame for context (who could arrive, who is out of the picture).
- Useful ideas: overloads and numbers, pressure on the ball, open vs blocked passing lanes, gaps between defenders, space behind or between lines, players being pulled out of position, width and compactness.
- If detection looks unreliable (no ball found, very few players, one team missing), say so in confidence_note and keep claims modest.

Write it tight:
- headline: one sentence, under 15 words.
- whats_happening: 2-4 sentences.
- key_points: 2-4 items, each a short title and one or two sentences.
- what_next: 1-2 sentences on the likely or best next action.
- confidence_note: one sentence on what the reading depends on."""


def colour_name(hex_str: str | None) -> str:
    if not hex_str:
        return "unknown"
    r, g, b = (int(hex_str[i:i + 2], 16) / 255 for i in (1, 3, 5))
    h, l, s = colorsys.rgb_to_hls(r, g, b)
    if l > 0.82:
        return "white"
    if l < 0.18:
        return "black"
    if s < 0.18:
        return "grey" if l < 0.6 else "light grey"
    hue = h * 360
    for limit, name in ((15, "red"), (40, "orange"), (65, "yellow"), (160, "green"),
                        (200, "light blue"), (255, "blue"), (290, "purple"), (335, "pink"), (361, "red")):
        if hue < limit:
            if name == "red" and l < 0.35:
                return "dark red"
            if name == "blue" and l < 0.3:
                return "navy"
            return name
    return "unknown"


def annotate(frame_bgr: np.ndarray, det: FrameDetections, zone: np.ndarray | None) -> np.ndarray:
    """Draw player labels, ball and zone outline onto a copy of the frame."""
    img = frame_bgr.copy()
    colours = {"A": (60, 60, 230), "B": (230, 140, 40), "O": (40, 200, 230)}
    scale = max(img.shape[1] / 1600, 0.6)
    for p in det.players:
        x, y = int(p.foot[0]), int(p.foot[1])
        cv2.ellipse(img, (x, y), (int(14 * scale), int(5 * scale)), 0, 0, 360, colours[p.team], 2)
        cv2.putText(img, p.id, (x - int(12 * scale), int(p.box[1]) - 4), cv2.FONT_HERSHEY_SIMPLEX,
                    0.55 * scale, (0, 0, 0), int(4 * scale), cv2.LINE_AA)
        cv2.putText(img, p.id, (x - int(12 * scale), int(p.box[1]) - 4), cv2.FONT_HERSHEY_SIMPLEX,
                    0.55 * scale, colours[p.team], max(1, int(1.5 * scale)), cv2.LINE_AA)
    if det.ball is not None:
        bx, by = int(det.ball[0]), int(det.ball[1])
        cv2.circle(img, (bx, by - int(10 * scale)), int(10 * scale), (0, 255, 255), 2)
    if zone is not None and len(zone) >= 3:
        cv2.polylines(img, [np.asarray(zone, np.int32)], True, (255, 255, 255), max(2, int(3 * scale)))
    return img


def _b64_jpeg(img: np.ndarray, max_side: int) -> str:
    h, w = img.shape[:2]
    s = min(1.0, max_side / max(h, w))
    if s < 1.0:
        img = cv2.resize(img, (int(w * s), int(h * s)), interpolation=cv2.INTER_AREA)
    ok, buf = cv2.imencode(".jpg", img, [cv2.IMWRITE_JPEG_QUALITY, 88])
    return base64.b64encode(buf.tobytes()).decode()


def _zone_crop(img: np.ndarray, zone: np.ndarray | None) -> np.ndarray | None:
    if zone is None or len(zone) < 3:
        return None
    x, y, w, h = cv2.boundingRect(np.asarray(zone, np.int32))
    pad = int(0.15 * max(w, h))
    H, W = img.shape[:2]
    x1, y1, x2, y2 = max(0, x - pad), max(0, y - pad), min(W, x + w + pad), min(H, y + h + pad)
    crop = img[y1:y2, x1:x2]
    return crop if crop.size else None


def _facts_for_model(scene: dict) -> dict:
    facts = dict(scene)
    facts["teams"] = {
        t: {**info, "colour": colour_name(info.get("shirt"))} for t, info in scene["teams"].items()
    }
    facts["players"] = [{k: v for k, v in r.items() if k != "foot"} for r in scene["players"]]
    return facts


def installed_models() -> list[str]:
    try:
        r = httpx.get(f"{OLLAMA_URL}/api/tags", timeout=3)
        r.raise_for_status()
        return [m["name"] for m in r.json().get("models", [])]
    except (httpx.HTTPError, ValueError):
        return []


def _has(models: list[str], name: str) -> bool:
    base = name if ":" in name else f"{name}:latest"
    return name in models or base in models


def explain(frame_bgr: np.ndarray, det: FrameDetections, zone: np.ndarray | None,
            scene: dict, question: str | None = None) -> dict:
    """Returns the explanation dict (SCHEMA fields) plus "model" naming what produced it."""
    models = installed_models()
    facts = json.dumps(_facts_for_model(scene), separators=(",", ":"))
    ask = question.strip() if question and question.strip() else "Explain what is happening in my zone."
    text = f"Facts (JSON):\n{facts}\n\nRequest: {ask}"

    attempts = []
    if _has(models, VISION_MODEL):
        annotated = annotate(frame_bgr, det, zone)
        images = [_b64_jpeg(annotated, 1280)]
        crop = _zone_crop(annotated, zone)
        if crop is not None:
            images.append(_b64_jpeg(crop, 896))
        note = ("\n\nImage 1 is the full frame with your zone outlined in white and players labelled."
                + (" Image 2 is a close-up of the zone." if len(images) > 1 else ""))
        attempts.append((VISION_MODEL, text + note, images))
    if _has(models, TEXT_MODEL):
        attempts.append((TEXT_MODEL, text, None))

    errors = []
    for model, content, images in attempts:
        try:
            out = _chat(model, content, images)
            out["model"] = model
            return out
        except (httpx.HTTPError, ValueError, KeyError) as e:
            errors.append(f"{model}: {e}")

    out = rule_based(scene)
    out["model"] = "rule-based (Ollama unavailable)" if not models else "rule-based"
    if errors:
        out["confidence_note"] += " Local model failed: " + "; ".join(errors)[:300]
    return out


def _chat(model: str, content: str, images: list[str] | None) -> dict:
    msg = {"role": "user", "content": content}
    if images:
        msg["images"] = images
    r = httpx.post(
        f"{OLLAMA_URL}/api/chat",
        json={
            "model": model,
            "messages": [{"role": "system", "content": SYSTEM}, msg],
            "format": SCHEMA,
            "stream": False,
            "keep_alive": "15m",
            "options": {"temperature": 0.3, "num_ctx": 8192},
        },
        timeout=TIMEOUT_S,
    )
    r.raise_for_status()
    data = json.loads(r.json()["message"]["content"])
    for key in SCHEMA["required"]:
        if key not in data:
            raise ValueError(f"missing {key}")
    data["key_points"] = [kp for kp in data["key_points"] if isinstance(kp, dict)][:5]
    return data


def rule_based(scene: dict) -> dict:
    """Deterministic summary straight from the facts, used when no model is reachable."""
    z, poss, car = scene["zone"], scene["possession"], scene["carrier"]
    names = {t: f"the {colour_name(i.get('shirt'))} team" for t, i in scene["teams"].items()}
    c = z["counts"]
    where = "the whole frame" if z["whole_frame"] else "your zone"
    points = []

    if z["overload"] == "even":
        head = f"Even numbers in {where}: {c['A']} v {c['B']}."
    else:
        t, n = z["overload"].split(" +")
        head = f"{names[t].capitalize()} have a {n}-player overload in {where}."
    points.append({"title": "Numbers", "detail": f"{names['A'].capitalize()}: {c['A']}, {names['B']}: {c['B']}."})

    if car:
        po = car["nearest_opponent"]
        pressure = (f"Nearest opponent {po['id']} is about {po['m']} m away; "
                    f"{car['opponents_within_5m']} opponent(s) within 5 m.") if po else "No opponent nearby."
        points.append({"title": f"{car['id']} on the ball", "detail": pressure})
        open_opts = [o for o in car["options"] if o["lane"] == "open"]
        if open_opts:
            best = ", ".join(f"{o['id']} (~{o['m']} m)" for o in open_opts[:3])
            points.append({"title": "Open passes", "detail": f"Clear lanes to {best}."})
        else:
            points.append({"title": "No clean pass", "detail": "Every visible teammate has an opponent in the lane."})
    if z["biggest_gaps"]:
        g = z["biggest_gaps"][0]
        points.append({"title": "Biggest gap",
                       "detail": f"About {g['m']} m between {g['between'][0]} and {g['between'][1]} ({names[g['team']]})."})

    if poss:
        happening = f"{names[poss['team']].capitalize()} have the ball through {poss['carrier']}."
    else:
        happening = "The ball wasn't found, so possession is unclear."
    return {
        "headline": head,
        "whats_happening": happening,
        "key_points": points[:4],
        "what_next": ("Look for the open lane or carry into the gap." if car else
                      "Mark the ball (press B and click it) for a fuller reading."),
        "confidence_note": "Generated from detected positions only; counts cover visible players.",
    }
