import numpy as np

from tacticview.scene import Metric, analyze, in_polygon, player_tooltip
from tacticview.vision import Detection, FrameDetections, assign_ids


def player(x, y, team, h=60):
    return Detection((x - 10, y - h, x + 10, y), 0.9, team=team)


def frame(players, ball=None):
    assign_ids(players)
    return FrameDetections(players, ball, {"A": (0, 0, 255), "B": (255, 0, 0)}, None, (1920, 1080))


def test_carrier_is_player_closest_to_ball():
    ps = [player(500, 600, "A"), player(560, 600, "B"), player(900, 600, "A")]
    s = analyze(frame(ps, ball=(505, 600)), None)
    assert s["possession"]["team"] == "A"
    assert s["possession"]["carrier"] == "A1"
    assert s["attacking_team"] == "A" and s["defending_team"] == "B"


def test_no_possession_when_ball_far_from_everyone():
    ps = [player(500, 600, "A"), player(900, 600, "B")]
    s = analyze(frame(ps, ball=(1500, 200)), None)
    assert s["possession"] is None and s["carrier"] is None


def test_passing_lane_blocked_by_opponent_on_the_line():
    carrier, open_mate, blocked_mate = player(400, 600, "A"), player(400, 800, "A"), player(1000, 600, "A")
    blocker = player(700, 600, "B")
    s = analyze(frame([carrier, open_mate, blocked_mate, blocker], ball=(400, 600)), None)
    lanes = {o["id"]: o for o in s["carrier"]["options"]}
    blocked = next(o for o in lanes.values() if o["lane"] == "blocked")
    assert blocked["blocked_by"] == [blocker.id]
    assert any(o["lane"] == "open" for o in lanes.values())


def test_zone_counts_and_overload():
    ps = [player(100, 500, "A"), player(150, 500, "A"), player(200, 500, "B"), player(1500, 500, "B")]
    zone = np.array([[0, 0], [400, 0], [400, 1080], [0, 1080]], float)
    s = analyze(frame(ps), zone)
    assert s["zone"]["counts"] == {"A": 2, "B": 1, "O": 0}
    assert s["zone"]["overload"] == "A +1"
    assert not s["zone"]["whole_frame"]
    assert 0.2 < s["zone"]["share_of_frame"] < 0.22


def test_gaps_reported_for_defending_team_widest_first():
    ps = [player(300, 500, "B"), player(500, 500, "B"), player(1100, 500, "B"), player(310, 500, "A")]
    s = analyze(frame(ps, ball=(310, 500)), None)
    gaps = s["zone"]["biggest_gaps"]
    assert all(g["team"] == "B" for g in gaps)
    assert gaps[0]["m"] > gaps[1]["m"]


def test_metric_uses_perspective_when_players_shrink_up_the_screen():
    near = [player(500 + i * 50, 900, "A", h=90) for i in range(3)]
    far = [player(500 + i * 50, 300, "A", h=30) for i in range(3)]
    m = Metric(near + far, 1080)
    assert m.m_per_px(300) > 2 * m.m_per_px(900)


def test_in_polygon_none_means_whole_frame():
    assert in_polygon(None, (5, 5))


def test_tooltip_mentions_ball_for_carrier():
    ps = [player(500, 600, "A"), player(560, 600, "B")]
    s = analyze(frame(ps, ball=(500, 600)), None)
    assert "On the ball" in player_tooltip(s, "A1")
    assert "Team B" in player_tooltip(s, "B1")
