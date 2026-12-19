import json

import httpx
import numpy as np
import pytest

from tacticview import explain as E
from tacticview.scene import analyze
from tacticview.vision import Detection, FrameDetections, assign_ids


@pytest.fixture
def setup():
    ps = [Detection((490, 540, 510, 600), 0.9, team="A"), Detection((550, 540, 570, 600), 0.9, team="B"),
          Detection((890, 540, 910, 600), 0.9, team="A")]
    assign_ids(ps)
    det = FrameDetections(ps, (500, 600), {"A": (0, 0, 220), "B": (255, 255, 255)}, None, (1280, 720))
    frame = np.zeros((720, 1280, 3), np.uint8)
    return frame, det, analyze(det, None)


@pytest.mark.parametrize("hex_str,name", [
    ("#ffffff", "white"), ("#000000", "black"), ("#dd2222", "red"), ("#2255dd", "blue"),
    ("#ffdd00", "yellow"), ("#808080", "grey"), (None, "unknown"),
])
def test_colour_names(hex_str, name):
    assert E.colour_name(hex_str) == name


def test_rule_based_has_every_field(setup):
    _, _, scene = setup
    out = E.rule_based(scene)
    for key in E.SCHEMA["required"]:
        assert out[key]
    assert "red team" in out["whats_happening"]


def test_falls_back_to_rules_when_ollama_is_down(setup, monkeypatch):
    frame, det, scene = setup
    monkeypatch.setattr(E, "installed_models", lambda: [])
    out = E.explain(frame, det, None, scene)
    assert out["model"].startswith("rule-based")


def test_uses_vision_model_with_images_then_falls_back_to_text(setup, monkeypatch):
    frame, det, scene = setup
    monkeypatch.setattr(E, "installed_models", lambda: [E.VISION_MODEL, E.TEXT_MODEL])
    calls = []

    def fake_chat(model, content, images):
        calls.append((model, images))
        if model == E.VISION_MODEL:
            raise httpx.ReadTimeout("slow")
        return {"headline": "h", "whats_happening": "w", "key_points": [], "what_next": "n",
                "confidence_note": "c"}

    monkeypatch.setattr(E, "_chat", fake_chat)
    zone = np.array([[400, 400], [700, 400], [700, 700]], float)
    out = E.explain(frame, det, zone, scene)
    assert out["model"] == E.TEXT_MODEL
    assert calls[0][0] == E.VISION_MODEL and len(calls[0][1]) == 2  # full frame + zone close-up
    assert calls[1] == (E.TEXT_MODEL, None)


def test_chat_rejects_incomplete_json(monkeypatch):
    class Resp:
        def raise_for_status(self):
            pass

        def json(self):
            return {"message": {"content": json.dumps({"headline": "only this"})}}

    monkeypatch.setattr(E.httpx, "post", lambda *a, **k: Resp())
    with pytest.raises(ValueError):
        E._chat("m", "c", None)
