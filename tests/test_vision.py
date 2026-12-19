import numpy as np

from tacticview.vision import Detection, assign_ids, assign_teams, pitch_hull


def _shirted_frame(colors):
    """Green pitch with one 'player' per colour: a shirt rectangle inside a person-sized box."""
    img = np.zeros((400, 100 * len(colors), 3), np.uint8)
    img[:] = (40, 140, 40)
    players = []
    for i, c in enumerate(colors):
        x = 100 * i + 30
        img[120:220, x:x + 40] = c
        players.append(Detection((x, 100, x + 40, 300), 0.9))
    return img, players


def test_two_kits_split_into_two_teams():
    red, blue = (30, 30, 220), (200, 60, 20)
    img, ps = _shirted_frame([red, blue, red, blue, red, blue])
    colors = assign_teams(img, ps)
    teams = [p.team for p in ps]
    assert set(teams) == {"A", "B"}
    assert teams[0] == teams[2] == teams[4] != teams[1]
    assert set(colors) == {"A", "B"}


def test_odd_kit_becomes_other():
    red, blue, yellow = (30, 30, 220), (200, 60, 20), (0, 230, 255)
    img, ps = _shirted_frame([red, red, red, red, blue, blue, blue, blue, yellow])
    assign_teams(img, ps)
    assert ps[-1].team == "O"


def test_ids_are_left_to_right_per_team():
    ps = [Detection((300, 0, 320, 50), 1, team="A"), Detection((100, 0, 120, 50), 1, team="A"),
          Detection((200, 0, 220, 50), 1, team="B")]
    assign_ids(ps)
    assert [p.id for p in ps] == ["A2", "A1", "B1"]


def test_pitch_hull_found_on_grass_and_skipped_otherwise():
    grass = np.zeros((200, 300, 3), np.uint8)
    grass[50:] = (40, 150, 40)
    assert pitch_hull(grass) is not None
    assert pitch_hull(np.full((200, 300, 3), 90, np.uint8)) is None
