import numpy as np

from tacticview.recorder import Clip, after_last_cut, shot_starts, trim_static_tail


def pitch_frames(n, shift_px=4, seed=0):
    """A textured 'pitch' panned a few pixels per frame, like a broadcast camera following play."""
    rng = np.random.default_rng(seed)
    base = rng.integers(0, 255, (180, 640 + n * shift_px, 3), dtype=np.uint8)
    base = (base * 0.3 + np.array([40, 140, 40]) * 0.7).astype(np.uint8)
    base = np.repeat(np.repeat(base[::8, ::8], 8, 0), 8, 1)[:180, : 640 + n * shift_px]
    return [base[:, i * shift_px: i * shift_px + 320].copy() for i in range(n)]


def test_static_tail_after_pause_is_trimmed_to_one_frame():
    frames = pitch_frames(10) + [pitch_frames(10)[-1].copy() for _ in range(5)]
    times = list(range(len(frames)))
    kept, t = trim_static_tail(frames, times)
    assert len(kept) == 10
    assert t[-1] == 9


def test_continuous_pan_has_no_cuts():
    assert shot_starts(pitch_frames(30)) == []


def test_hard_cut_is_found_and_clip_starts_after_it():
    first = pitch_frames(12, seed=1)
    second = [np.full_like(f, (30, 30, 200)) for f in pitch_frames(8, seed=2)]  # very different shot
    for f in second:
        f[60:120, 100:220] = (240, 240, 240)
    frames = first + second
    kept, times = after_last_cut(frames, list(range(len(frames))))
    assert times[0] == 12 and len(kept) == 8


def test_dissolve_is_treated_as_a_cut():
    # Both shots keep moving while they blend, as in real broadcast dissolves.
    a, b = pitch_frames(16, shift_px=12, seed=3), pitch_frames(16, shift_px=12, seed=4)
    weights = (0.2, 0.4, 0.6, 0.8)
    mix = [(a[10 + k] * (1 - w) + b[k] * w).astype(np.uint8) for k, w in enumerate(weights)]
    frames = a[:10] + mix + b[len(weights):]
    starts = shot_starts(frames)
    assert starts and 10 <= starts[-1] <= 15


def test_clip_duration():
    assert Clip([np.zeros((2, 2, 3))] * 3, [0.0, 0.5, 1.25], 6).duration == 1.25


def test_soft_boundary_near_the_end_keeps_the_earlier_footage():
    # A dissolve-like blend in the last second would leave under 2 s, so the clip reaches back.
    a, b = pitch_frames(20, shift_px=12, seed=5), pitch_frames(10, shift_px=12, seed=6)
    weights = (0.2, 0.4, 0.6, 0.8)
    mix = [(a[14 + k] * (1 - w) + b[k] * w).astype(np.uint8) for k, w in enumerate(weights)]
    frames = a[:14] + mix + b[4:7]
    times = [i / 6 for i in range(len(frames))]
    kept, _ = after_last_cut(frames, times)
    assert len(kept) == len(frames)
