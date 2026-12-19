import cv2
import numpy as np
import pytest

from tacticview import video_explain as V
from tacticview.pipeline import Capture
from tacticview.recorder import Clip
from tacticview.vision import FrameDetections


def test_crop_box_pads_the_zone_and_falls_back_to_full_frame():
    zone = np.array([[0.25, 0.25], [0.75, 0.25], [0.75, 0.75]])
    x1, y1, x2, y2 = V.crop_box(zone, 1000, 500)
    assert x1 < 250 and x2 > 750 and y1 < 125 and y2 > 375
    assert V.crop_box(None, 1000, 500) == (0, 0, 1000, 500)


def test_write_clip_produces_a_readable_video(tmp_path):
    frames = [np.full((400, 800, 3), i * 20, np.uint8) for i in range(8)]
    path = str(tmp_path / "c.mp4")
    w, h = V.write_clip(Clip(frames, [i / 6 for i in range(8)], 6.0), np.array([[0.1, 0.1], [0.5, 0.1], [0.5, 0.6]]), path)
    cap = cv2.VideoCapture(path)
    assert cap.isOpened() and int(cap.get(cv2.CAP_PROP_FRAME_COUNT)) == 8
    assert max(w, h) <= V.MAX_SIDE and w % 2 == 0 and h % 2 == 0


def test_parse_json_handles_fences_and_chatter():
    reply = 'Sure!\n```json\n{"headline": "h", "whats_happening": "w", "key_points": [{"title": "t", "detail": "d"}, "junk"],' \
            ' "what_next": "n", "confidence_note": "c"}\n```'
    out = V.parse_json(reply)
    assert out["headline"] == "h" and out["key_points"] == [{"title": "t", "detail": "d"}]


def test_parse_json_rejects_missing_fields():
    with pytest.raises(ValueError):
        V.parse_json('{"headline": "only"}')


def test_short_clip_is_refused_before_loading_the_model():
    with pytest.raises(ValueError, match="too short"):
        V._explain_clip(Clip([np.zeros((10, 10, 3), np.uint8)] * 3, [0, 0.1, 0.2], 6), None, None, None)


@pytest.fixture
def capture_with(monkeypatch):
    def make(clip, available=True, fails=False):
        frame = np.zeros((100, 200, 3), np.uint8)
        cap = Capture(frame, lambda: clip)
        cap.det = FrameDetections([], None, {}, None, (200, 100))
        monkeypatch.setattr(V, "available", lambda: available)
        if fails:
            monkeypatch.setattr(V, "explain_clip", lambda *a, **k: (_ for _ in ()).throw(RuntimeError("boom")))
        else:
            monkeypatch.setattr(V, "explain_clip", lambda *a, **k: {"headline": "video", "model": "vid"})
        monkeypatch.setattr(Capture, "explain", lambda self, *a, **k: {"headline": "still", "confidence_note": "c"})
        return cap
    return make


def test_live_capture_uses_the_video_model(capture_with):
    clip = Clip([np.zeros((10, 10, 3), np.uint8)] * 10, [i / 6 for i in range(10)], 6)
    assert capture_with(clip).explain_moment(None, {})["headline"] == "video"


@pytest.mark.parametrize("clip_ok,available,fails,reason", [
    (False, True, False, "no recent footage"),
    (True, False, False, "isn't downloaded"),
    (True, True, True, "Video reading failed"),
])
def test_live_capture_falls_back_to_the_still_frame(capture_with, clip_ok, available, fails, reason):
    clip = Clip([np.zeros((10, 10, 3), np.uint8)] * 10, [i / 6 for i in range(10)], 6) if clip_ok else None
    out = capture_with(clip, available, fails).explain_moment(None, {})
    assert out["headline"] == "still" and reason in out["confidence_note"]
