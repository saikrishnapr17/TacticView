"""Explain the last few seconds of play with a video-language model (Qwen2.5-VL via MLX).

The clip is cropped to the user's zone first, so players are several times larger
than they'd be in the full broadcast frame, then written to a temporary MP4 and
handed to the model as real video input.
"""
from __future__ import annotations

import json
import os
import re
import tempfile
import threading
import time
from concurrent.futures import ThreadPoolExecutor

import cv2
import numpy as np

from .explain import SCHEMA, colour_name
from .recorder import Clip

MODEL_ID = os.environ.get("TACTICVIEW_VIDEO_MODEL", "mlx-community/Qwen2.5-VL-7B-Instruct-4bit")
SAMPLE_FPS = float(os.environ.get("TACTICVIEW_VIDEO_FPS", "3"))
MAX_SIDE = int(os.environ.get("TACTICVIEW_VIDEO_MAX_SIDE", "672"))
MAX_TOKENS = 900
MIN_FRAMES = 6
MIN_SECONDS = 1.0

_model = None
_processor = None
_lock = threading.Lock()
# MLX state is tied to the thread that created it, so every model call runs on this one thread.
_mlx_thread = ThreadPoolExecutor(max_workers=1, thread_name_prefix="tacticview-mlx")

PROMPT = """You are TacticView, a football (soccer) analyst. Someone was watching a match, paused it, and drew a zone on the screen. This video is the last {secs:.1f} seconds of play before the pause{cropped}. The final frame is the moment they paused on.

Explain, in plain language a fan or amateur coach understands, how this moment developed and what is happening tactically now.

What to look for: who has the ball and how it got there (passes, dribbles, a turnover), runs off the ball (in behind, dropping short, overlapping, dragging a defender away), pressing and how quickly defenders close down, whether the defensive line steps up or drops, and space opening or closing.

Teams are known only by shirt colour; call them "the <colour> team". You don't know names, the score or the competition; don't invent them, and don't assume players' gender. Describe only what you can actually see; if the view is unclear (camera cut, replay, too far away), say so.
{facts}
Reply with only a JSON object, no other text, with exactly these keys:
{{"headline": "one sentence, under 15 words",
 "whats_happening": "2-4 sentences on how the moment built up and where it stands now",
 "key_points": [{{"title": "short", "detail": "one or two sentences"}}, ...2 to 4 items],
 "what_next": "1-2 sentences on the likely or best next action",
 "confidence_note": "one sentence on what this reading depends on"}}"""


def model_path() -> str | None:
    """Local path of the downloaded model, or None if it isn't downloaded."""
    if os.path.isdir(MODEL_ID):
        return MODEL_ID
    try:
        from huggingface_hub import snapshot_download

        return snapshot_download(MODEL_ID, local_files_only=True)
    except Exception:
        return None


def available() -> bool:
    import importlib.util

    if importlib.util.find_spec("mlx_vlm") is None:
        return False
    return model_path() is not None


def preload() -> None:
    """Load the model in the background (about 4 s) so the first Live capture doesn't wait for it."""
    _mlx_thread.submit(_load)


def _load() -> None:
    global _model, _processor
    with _lock:
        if _model is None:
            from mlx_vlm import load as mlx_load

            path = model_path()
            if path is None:
                raise RuntimeError(f"{MODEL_ID} is not downloaded")
            _model, _processor = mlx_load(path)


def crop_box(zone_norm: np.ndarray | None, w: int, h: int, pad: float = 0.2) -> tuple[int, int, int, int]:
    """Bounding box (x1, y1, x2, y2) of the zone, padded for context. zone_norm is in 0..1 coordinates."""
    if zone_norm is None or len(zone_norm) < 3:
        return 0, 0, w, h
    pts = np.asarray(zone_norm, float) * [w, h]
    x1, y1 = pts.min(axis=0)
    x2, y2 = pts.max(axis=0)
    px, py = (x2 - x1) * pad, (y2 - y1) * pad
    x1, y1 = max(0, int(x1 - px)), max(0, int(y1 - py))
    x2, y2 = min(w, int(x2 + px)), min(h, int(y2 + py))
    if x2 - x1 < 32 or y2 - y1 < 32:
        return 0, 0, w, h
    return x1, y1, x2, y2


def write_clip(clip: Clip, zone_norm: np.ndarray | None, path: str) -> tuple[int, int]:
    """Crop every frame to the zone, scale to at most MAX_SIDE, outline the zone, write an MP4."""
    h, w = clip.frames[0].shape[:2]
    x1, y1, x2, y2 = crop_box(zone_norm, w, h)
    cw, ch = x2 - x1, y2 - y1
    s = min(1.0, MAX_SIDE / max(cw, ch)) if max(cw, ch) > MAX_SIDE else min(2.0, MAX_SIDE / max(cw, ch))
    ow, oh = max(28, int(cw * s) // 2 * 2), max(28, int(ch * s) // 2 * 2)
    outline = None
    if zone_norm is not None and len(zone_norm) >= 3:
        pts = (np.asarray(zone_norm, float) * [w, h] - [x1, y1]) * [ow / cw, oh / ch]
        outline = pts.astype(np.int32)

    fps = clip.fps if clip.fps > 0 else 6.0
    writer = cv2.VideoWriter(path, cv2.VideoWriter_fourcc(*"mp4v"), fps, (ow, oh))
    if not writer.isOpened():
        raise RuntimeError("Couldn't write the temporary clip")
    for frame in clip.frames:
        if frame.shape[:2] != (h, w):
            frame = cv2.resize(frame, (w, h))
        out = cv2.resize(frame[y1:y2, x1:x2], (ow, oh), interpolation=cv2.INTER_AREA if s < 1 else cv2.INTER_CUBIC)
        if outline is not None:
            cv2.polylines(out, [outline], True, (255, 255, 255), 2, cv2.LINE_AA)
        writer.write(out)
    writer.release()
    return ow, oh


def _facts_text(scene: dict | None) -> str:
    if not scene:
        return ""
    lines = []
    teams = scene.get("teams", {})
    names = {t: colour_name(i.get("shirt")) for t, i in teams.items() if i.get("count")}
    if names.get("A") and names.get("B"):
        lines.append(f"Shirt colours detected: {names['A']} and {names['B']}.")
    z = scene.get("zone", {})
    if z.get("counts"):
        c = z["counts"]
        lines.append(f"In the paused frame, inside the zone: {c.get('A', 0)} {names.get('A', 'team A')} "
                     f"and {c.get('B', 0)} {names.get('B', 'team B')} players.")
    poss = scene.get("possession")
    if poss:
        lines.append(f"In the paused frame the {names.get(poss['team'], poss['team'])} team appears to have the ball.")
    if not lines:
        return ""
    return "\nAutomatic detection on the paused frame (may contain errors; trust the video if they disagree):\n- " + "\n- ".join(lines) + "\n"


def parse_json(text: str) -> dict:
    """Pull the first JSON object out of the model's reply and check it has the required fields."""
    text = re.sub(r"^```(?:json)?|```$", "", text.strip(), flags=re.MULTILINE).strip()
    start = text.find("{")
    if start < 0:
        raise ValueError("no JSON object in reply")
    data, _ = json.JSONDecoder().raw_decode(text[start:])
    missing = [k for k in SCHEMA["required"] if k not in data]
    if missing:
        raise ValueError(f"reply missing {', '.join(missing)}")
    kps = data.get("key_points") or []
    data["key_points"] = [kp for kp in kps if isinstance(kp, dict) and "title" in kp and "detail" in kp][:5]
    for k in ("headline", "whats_happening", "what_next", "confidence_note"):
        data[k] = str(data[k])
    return data


def explain_clip(clip: Clip, zone_norm: np.ndarray | None, scene: dict | None = None,
                 question: str | None = None) -> dict:
    """Run the video model on the clip. Raises on failure so callers can fall back."""
    return _mlx_thread.submit(_explain_clip, clip, zone_norm, scene, question).result()


def _explain_clip(clip: Clip, zone_norm, scene, question) -> dict:
    from mlx_vlm import generate
    from mlx_vlm.prompt_utils import apply_chat_template

    if len(clip.frames) < MIN_FRAMES or clip.duration < MIN_SECONDS:
        raise ValueError(f"clip too short ({clip.duration:.1f} s since the last camera cut)")
    _load()
    fd, path = tempfile.mkstemp(suffix=".mp4", prefix="tacticview_")
    os.close(fd)
    try:
        write_clip(clip, zone_norm, path)
        cropped = " (cropped to the zone, which is outlined in white)" if zone_norm is not None else ""
        text = PROMPT.format(secs=clip.duration, cropped=cropped, facts=_facts_text(scene))
        if question and question.strip():
            text += f"\n\nThe viewer specifically asks: {question.strip()}"
        fps = max(min(SAMPLE_FPS, clip.fps), 2.5 / clip.duration)  # always at least two sampled frames
        t0 = time.time()
        with _lock:  # one generation at a time on the shared model
            prompt = apply_chat_template(_processor, _model.config, text, num_images=0, video=[path], fps=fps)
            result = generate(_model, _processor, prompt, video=[path], fps=fps,
                              max_tokens=MAX_TOKENS, temperature=0.2, verbose=False)
        reply = getattr(result, "text", result)
        data = parse_json(reply)
        data["model"] = f"{MODEL_ID.split('/')[-1]} (video, {clip.duration:.1f} s, {time.time() - t0:.0f} s)"
        return data
    finally:
        try:
            os.remove(path)
        except OSError:
            pass
