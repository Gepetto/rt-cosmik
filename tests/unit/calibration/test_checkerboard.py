"""Checkerboard calibration on rendered views of a board seen by cameras of known pose."""
import glob
import os
import sys

import cv2
import numpy as np
import pytest

sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), "../../../src")))

from rtcosmik.calibration import checkerboard as cb  # noqa: E402

SQUARE = 0.1          # m
SQUARES = (7, 8)      # squares along the board's x and y: 6 x 7 inner corners
WIDTH, HEIGHT = 640, 480
K = np.array([[600.0, 0.0, 320.0], [0.0, 600.0, 240.0], [0.0, 0.0, 1.0]])
NO_DISTORTION = np.zeros(5)

# Camera 2 sits 0.8 m to the right of camera 1, turned 20 degrees towards it.
BASELINE = 0.8
TOE_IN = np.radians(20.0)


def rot_x(angle):
    c, s = np.cos(angle), np.sin(angle)
    return np.array([[1.0, 0.0, 0.0], [0.0, c, -s], [0.0, s, c]])


def rot_y(angle):
    c, s = np.cos(angle), np.sin(angle)
    return np.array([[c, 0.0, s], [0.0, 1.0, 0.0], [-s, 0.0, c]])


def board_texture(pixels_per_square=80):
    """The board with a white margin of one square, and its pixels per metre."""
    nx, ny = SQUARES
    texture = np.full(((ny + 2) * pixels_per_square, (nx + 2) * pixels_per_square), 255, np.uint8)
    for i in range(nx):
        for j in range(ny):
            if (i + j) % 2 == 0:
                texture[(j + 1) * pixels_per_square:(j + 2) * pixels_per_square,
                        (i + 1) * pixels_per_square:(i + 2) * pixels_per_square] = 0
    return texture, pixels_per_square / SQUARE


def render(board_R, board_T, camera_R=np.eye(3), camera_C=np.zeros(3)):
    """The board, posed in camera 1's frame, seen by a camera at ``camera_C`` with axes ``camera_R``."""
    texture, scale = board_texture()
    R = camera_R.T @ board_R
    T = camera_R.T @ (np.asarray(board_T) - camera_C)
    plane_to_image = K @ np.column_stack([R[:, 0], R[:, 1], T])
    texture_to_plane = np.array([[1 / scale, 0.0, -SQUARE], [0.0, 1 / scale, -SQUARE], [0.0, 0.0, 1.0]])
    # Drawn larger, then averaged down: a pixel sees an area, as a camera's does.
    fine = 4
    enlarge = np.array([[fine, 0.0, (fine - 1) / 2], [0.0, fine, (fine - 1) / 2], [0.0, 0.0, 1.0]])
    image = cv2.warpPerspective(texture, enlarge @ plane_to_image @ texture_to_plane,
                                (WIDTH * fine, HEIGHT * fine), borderValue=255)
    image = cv2.resize(image, (WIDTH, HEIGHT), interpolation=cv2.INTER_AREA)
    return cv2.cvtColor(image, cv2.COLOR_GRAY2BGR)


def render_bowed(bulge, board_R, board_T, camera_R=np.eye(3), camera_C=np.zeros(3)):
    """:func:`render`'s view of a board whose centre stands ``bulge`` (m) off its corners' plane."""
    nx, ny = SQUARES
    x, y = np.meshgrid(np.arange(nx + 1) - 1.0, np.arange(ny + 1) - 1.0)   # squares' corners
    dome = (1 - (2 * x / (nx - 2) - 1) ** 2) * (1 - (2 * y / (ny - 2) - 1) ** 2)
    dome[[0, -1]], dome[:, [0, -1]] = 0.0, 0.0       # outside the inner corners: flat
    points = np.stack([x * SQUARE, y * SQUARE, bulge * dome], axis=-1)
    projected = ((points @ board_R.T + board_T - camera_C) @ camera_R) @ K.T
    fine = 4                                         # drawn larger, then averaged down
    pixels = (projected[..., :2] / projected[..., 2:] + 0.5) * fine - 0.5
    image = np.full((HEIGHT * fine, WIDTH * fine), 255, np.uint8)
    for j in range(ny):
        for i in range(nx):
            if (i + j) % 2 == 0:
                square = pixels[[j, j, j + 1, j + 1], [i, i + 1, i + 1, i]]
                cv2.fillConvexPoly(image, np.round(square * 256).astype(np.int32), 0, shift=8)
    image = cv2.resize(image, (WIDTH, HEIGHT), interpolation=cv2.INTER_AREA)
    return cv2.cvtColor(image, cv2.COLOR_GRAY2BGR)


def board_poses():
    """Ten board poses in front of both cameras, tilted both ways."""
    tilts = [(0, 0), (25, 0), (-25, 0), (0, 25), (0, -25),
             (20, 20), (-20, 20), (20, -20), (-20, -20), (10, -30)]
    places = [(0.0, -0.4, 2.4), (0.1, -0.3, 2.2), (-0.1, -0.5, 2.6), (0.2, -0.4, 2.8),
              (0.0, -0.2, 2.0), (0.3, -0.5, 2.5), (-0.2, -0.3, 2.3), (0.1, -0.6, 3.0),
              (0.2, -0.2, 2.1), (-0.1, -0.4, 2.7)]
    return [(rot_x(np.radians(a)) @ rot_y(np.radians(b)), np.array(place))
            for (a, b), place in zip(tilts, places)]


@pytest.fixture(scope="module")
def shots(tmp_path_factory):
    """Globs of the two cameras' images of the same ten board poses."""
    root = tmp_path_factory.mktemp("board")
    camera_R, camera_C = rot_y(-TOE_IN), np.array([BASELINE, 0.0, 0.0])
    for name in ("cam_1", "cam_2"):
        (root / name).mkdir()
    for index, (board_R, board_T) in enumerate(board_poses()):
        cv2.imwrite(str(root / "cam_1" / f"img_{index}.png"), render(board_R, board_T))
        cv2.imwrite(str(root / "cam_2" / f"img_{index}.png"),
                    render(board_R, board_T, camera_R, camera_C))
    return str(root / "cam_1" / "*.png"), str(root / "cam_2" / "*.png")


@pytest.fixture(autouse=True)
def board(monkeypatch):
    monkeypatch.setattr(cb.settings, "checkerboard_rows", SQUARES[0] - 1)
    monkeypatch.setattr(cb.settings, "checkerboard_columns", SQUARES[1] - 1)
    monkeypatch.setattr(cb.settings, "checkerboard_square_size", SQUARE)


def test_grid_is_the_inner_corners_one_square_apart():
    size, corners = cb.checkerboard_grid()
    assert size == (6, 7)
    assert corners.shape == (42, 3)
    assert np.allclose(corners[0], [0.0, 0.0, 0.0])
    assert np.allclose(corners[1], [0.1, 0.0, 0.0])
    assert np.allclose(corners[-1], [0.5, 0.6, 0.0])


def test_intrinsics_recover_the_camera(shots):
    reprojection, mtx, dist, board = cb.calibrate_intrinsics(shots[0], show=False)
    assert reprojection < 0.3
    assert mtx[0, 0] == pytest.approx(600.0, rel=0.02)
    assert mtx[1, 1] == pytest.approx(600.0, rel=0.02)
    assert mtx[0, 2] == pytest.approx(320.0, abs=10.0)
    assert mtx[1, 2] == pytest.approx(240.0, abs=10.0)
    assert cb.board_bulge(board) < 0.001     # the rendered board is flat


def test_stereo_pair_recovers_the_second_camera(shots):
    rmse, R, T = cb.calibrate_stereo_pair(K, NO_DISTORTION, K, NO_DISTORTION, *shots, show=False)
    assert rmse < 0.3
    # p_2 = R p_1 + T: camera 2's centre, in camera 1's frame, is -R^T T.
    assert np.allclose(-R.T @ T.reshape(3), [0.8, 0.0, 0.0], atol=0.01)
    # Its optical axis is turned 20 degrees towards camera 1: sin and cos of 20 degrees.
    assert np.allclose(R.T @ [0.0, 0.0, 1.0], [-0.3420, 0.0, 0.9397], atol=0.01)
    assert np.allclose(R.T @ [0.0, 1.0, 0.0], [0.0, 1.0, 0.0], atol=0.01)


def test_shared_views_count_only_shots_seen_by_both(shots, tmp_path):
    for name in ("cam_1", "cam_2"):
        (tmp_path / name).mkdir()
    blank = np.full((HEIGHT, WIDTH, 3), 255, np.uint8)
    for index in range(4):
        for name, pattern in zip(("cam_1", "cam_2"), shots):
            image = cv2.imread(os.path.join(os.path.dirname(pattern), f"img_{index}.png"))
            hidden = (name == "cam_1" and index == 1) or (name == "cam_2" and index == 3)
            cv2.imwrite(str(tmp_path / name / f"img_{index}.png"), blank if hidden else image)

    counted = cb.count_shared_checkerboard_views(
        str(tmp_path / "cam_1" / "*.png"), str(tmp_path / "cam_2" / "*.png"))
    assert counted == (2, 4)


def test_no_board_in_any_image_is_an_error(tmp_path):
    cv2.imwrite(str(tmp_path / "img_0.png"), np.full((HEIGHT, WIDTH, 3), 255, np.uint8))
    with pytest.raises(ValueError, match="no checkerboard"):
        cb.calibrate_intrinsics(str(tmp_path / "*.png"), show=False)


def test_find_checkerboard_without_an_image_is_none():
    assert cb.find_checkerboard(None, (6, 7)) is None


def test_corner_order_must_agree_between_the_two_views():
    forward = np.array([[[0.0, 0.0]], [[10.0, 0.0]], [[10.0, 10.0]]])
    assert cb.corners_consistently_ordered(forward, forward + 50.0)
    assert not cb.corners_consistently_ordered(forward, forward[::-1])


# --- the views kept while the board moves ---------------------------------------

BOARD = (6, 7)  # corners per row, rows
IMAGE = (WIDTH, HEIGHT)


def corners_at(x, y, step=30.0, shear=0.0):
    """A board's corners seen square on, its first corner at (x, y) px, ``step`` px apart.

    ``shear`` slants its columns, as a tilted board does.
    """
    columns, rows = np.meshgrid(np.arange(BOARD[0]), np.arange(BOARD[1]))
    points = np.stack([x + step * (columns + shear * rows), y + step * rows], axis=-1)
    return points.reshape(-1, 1, 2).astype(np.float32)


def held(selector, corners, frames=10):
    """Offer the same corners ``frames`` times, as a board held still: how many sets were kept."""
    return sum(selector.offer(corners) for _ in range(frames))


def test_a_board_held_still_in_a_new_place_is_kept_once():
    selector = cb.ShotSelector({0: IMAGE}, [], BOARD)
    kept = [selector.offer({0: corners_at(250, 150)}) for _ in range(10)]
    assert kept.count(True) == 1
    assert not kept[0]  # still over several frames, not one


def test_a_moving_board_is_never_kept():
    selector = cb.ShotSelector({0: IMAGE}, [], BOARD)
    assert not any(selector.offer({0: corners_at(100 + 3.0 * frame, 150)}) for frame in range(30))


def test_a_set_waits_for_the_board_to_be_still_in_every_camera_that_sees_it():
    # The cameras are not synchronised: a still view and a moving one may show
    # two poses, and the moving one is blurred.
    selector = cb.ShotSelector({0: IMAGE, 2: IMAGE}, [(0, 2)], BOARD)
    assert not any(selector.offer({0: corners_at(250, 150), 2: corners_at(100 + 3.0 * frame, 150)})
                   for frame in range(10))
    # A camera that does not see the board holds nothing back.
    assert held(selector, {0: corners_at(250, 150), 2: None}) == 1


def test_a_view_close_to_a_kept_one_is_not_new():
    selector = cb.ShotSelector({0: IMAGE}, [], BOARD)
    assert held(selector, {0: corners_at(250, 150)}) == 1
    assert held(selector, {0: corners_at(270, 160)}) == 0  # 20 px aside
    assert held(selector, {0: corners_at(400, 150)}) == 1  # 150 px aside


def test_a_board_at_the_edge_of_the_image_is_not_new():
    # Its outer corners may be cut off or misplaced.
    selector = cb.ShotSelector({0: IMAGE}, [], BOARD)
    assert held(selector, {0: corners_at(4, 150)}) == 0


def test_a_view_both_cameras_share_is_new_to_their_pair():
    selector = cb.ShotSelector({0: IMAGE, 2: IMAGE}, [(0, 2)], BOARD)
    left, right = corners_at(250, 150), corners_at(20, 150)
    assert held(selector, {0: left, 2: None}) == 1
    assert held(selector, {0: None, 2: right}) == 1
    assert selector.progress()[1] == {(0, 2): 0}
    # Each camera saw its view before, never both together.
    assert held(selector, {0: left, 2: right}) == 1
    assert selector.progress()[1] == {(0, 2): 1}


def test_the_bars_fill_as_the_board_covers_the_image_close_and_tilted():
    selector = cb.ShotSelector({0: IMAGE}, [], BOARD)
    for x in (20, 250, 460):
        for y in (20, 150, 280):
            held(selector, {0: corners_at(x, y)})
    x_spread, y_spread, size, skew = selector.progress()[0][0]
    assert (x_spread, y_spread) == (1.0, 1.0)
    assert size < 1.0 and skew == 0.0  # far, and never tilted
    assert not selector.enough()

    held(selector, {0: corners_at(200, 150, step=45)})
    held(selector, {0: corners_at(200, 100, shear=0.3)})
    assert selector.progress()[0][0] == [1.0, 1.0, 1.0, 1.0]
    assert selector.enough()


def test_the_position_bars_fill_over_half_the_image():
    # A large board in front of two cameras hardly covers more: 0.54 to 0.66 of
    # the width and 0.53 to 0.61 of the height over 59 views in the lab.
    selector = cb.ShotSelector({0: IMAGE}, [], BOARD)
    selector.views[0] = [np.array([0.32, 0.30, 0.2, 0.1]), np.array([0.85, 0.84, 0.2, 0.1])]
    assert selector.progress()[0][0][:2] == [1.0, 1.0]
    selector.views[0] = [np.array([0.32, 0.30, 0.2, 0.1]), np.array([0.72, 0.70, 0.2, 0.1])]
    assert max(selector.progress()[0][0][:2]) < 1.0


def test_enough_waits_for_each_pair_to_share_enough_views():
    selector = cb.ShotSelector({0: IMAGE, 2: IMAGE}, [(0, 2)], BOARD)

    def both(**place):
        return {0: corners_at(**place), 2: corners_at(**place)}

    held(selector, both(x=200, y=150, step=45))
    held(selector, both(x=200, y=100, shear=0.3))
    for x in (20, 240, 460):
        for y in (20, 150, 280):
            held(selector, both(x=x, y=y))
    bars, pairs = selector.progress()
    assert bars == {0: [1.0] * 4, 2: [1.0] * 4}
    assert pairs == {(0, 2): 11}
    assert not selector.enough()

    for x in (130, 350):
        for y in (20, 150):
            held(selector, both(x=x, y=y))
    assert selector.progress()[1] == {(0, 2): 15}
    assert selector.enough()


def test_the_quick_search_finds_the_board_and_gives_up_without_one(shots):
    image = cv2.imread(sorted(glob.glob(shots[0]))[0])
    assert cb.find_checkerboard(image, BOARD, refine=False, fast=True) is not None
    blank = np.full((HEIGHT, WIDTH, 3), 255, np.uint8)
    assert cb.find_checkerboard(blank, BOARD, refine=False, fast=True) is None
