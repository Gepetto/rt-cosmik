"""Which finger a thumb touches, from the worn camera's estimate of the hand."""
import numpy as np
import pytest

from rtcosmik.hands.touch import NO_TOUCH, RISE, SMOOTHING, TouchDetector

DT = 0.025
PX_PER_M = 1000.0           # the hand seen from 0.7 m


def _hand(touched=None, apart=0.02, contact=0.0, curled=False):
    """A hand's estimate, its fingers straight along Y but the ``touched`` one, bent to
    the thumb, their tips ``apart`` (m); ``curled``: on themselves, as in a fist."""
    joints = np.zeros((21, 3))
    joints[1:5] = [[-0.03, 0.03, 0.0], [-0.04, 0.05, 0.02], [-0.03, 0.07, 0.035], [-0.02, 0.09, 0.045]]
    for finger in range(4):
        base = np.array([-0.025 + 0.02 * finger, 0.09, 0.0])
        tip = base + [0.0, 0.09, 0.0]
        if finger == touched:
            away = np.array([0.6, 0.8, 0.0])
            tip = joints[4] + apart * away
        first = 5 + 4 * finger
        joints[first:first + 4] = base + np.linspace(0, 1, 4)[:, None] * (tip - base)
        if finger == touched and curled:
            joints[first + 1:first + 3] += [0.0, 0.05, 0.0]
    return {"joints3d": joints, "joints2d": joints[:, :2] * PX_PER_M, "contact_score": contact}


def _after(detector, hand, seconds=0.5):
    for _ in range(round(seconds / DT)):
        touch = detector(hand, DT)
    return touch


@pytest.mark.parametrize("finger", range(4))
def test_the_finger_at_the_thumbs_tip_is_touched(finger):
    assert _after(TouchDetector(), _hand(finger)) == (finger, 1.0)


def test_an_open_hand_and_tips_5_cm_apart_touch_nothing():
    assert _after(TouchDetector(), _hand()) == NO_TOUCH
    assert _after(TouchDetector(), _hand(0, apart=0.06)) == NO_TOUCH


def test_a_thumb_on_a_fist_is_no_touch_of_the_tips():
    assert _after(TouchDetector(), _hand(1, curled=True)) == NO_TOUCH


def test_a_touch_comes_and_goes_within_a_tenth_of_a_second_or_so():
    detector = TouchDetector()
    assert _after(detector, _hand(0), 2 * SMOOTHING + RISE).weight > 0.9
    assert _after(detector, _hand(), 3 * SMOOTHING + RISE) == NO_TOUCH


def test_a_hand_not_seen_lets_go():
    detector = TouchDetector()
    _after(detector, _hand(0))
    assert _after(detector, None, 0.3) == NO_TOUCH


def test_from_one_finger_to_the_next_the_first_is_weighed_out_before_the_second_in():
    detector = TouchDetector()
    _after(detector, _hand(0))
    touches = [detector(_hand(1), DT) for _ in range(20)]
    fingers = [touch.finger for touch in touches if touch.finger is not None]
    assert fingers == sorted(fingers) and touches[-1] == (1, 1.0)
    changes = [k for k in range(1, 20) if touches[k - 1].finger == 0 and touches[k].finger == 1]
    assert all(touches[k - 1].weight + touches[k].weight < 1 for k in changes)


def test_two_fingers_holding_an_object_do_not_touch():
    detector = TouchDetector()
    assert _after(detector, _hand(0, contact=1.0), 1.0) == NO_TOUCH
    assert _after(detector, _hand(0), 1.0) == (0, 1.0)        # put down


def test_an_object_is_known_from_one_image_to_the_next_that_tells():
    detector = TouchDetector()
    _after(detector, _hand(0, contact=1.0), 1.0)
    untold = _hand(0)
    del untold["contact_score"]
    assert _after(detector, untold, 0.5) == NO_TOUCH


def test_images_skipped_count_as_time():
    every, some = TouchDetector(), TouchDetector()
    for _ in range(3):
        some(_hand(0), 2 * DT)
    assert _after(every, _hand(0), 6 * DT).weight == pytest.approx(some(_hand(0), 0.0).weight, abs=0.1)
