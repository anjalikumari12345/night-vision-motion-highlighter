import numpy as np
import pytest

from nightvision import EDGE_DETECTORS, MotionHighlighter, Params, detect_edges, motion_mask
from nightvision.synthetic import make_scene


def test_identical_frames_give_no_motion():
    frame = np.full((60, 80), 40, np.uint8)
    assert motion_mask(frame, frame.copy(), Params()).sum() == 0


def test_changed_region_is_detected():
    a = np.full((60, 80), 20, np.uint8)
    b = a.copy()
    b[20:40, 30:50] = 120
    mask = motion_mask(a, b, Params())
    assert mask[30, 40] == 255
    assert mask[5, 5] == 0


@pytest.mark.parametrize("detector", EDGE_DETECTORS)
def test_every_detector_finds_a_step_edge(detector):
    img = np.zeros((40, 40), np.uint8)
    img[:, 20:] = 200
    edges = detect_edges(img, detector)
    assert edges.shape == img.shape and edges.dtype == np.uint8
    assert edges[:, 18:22].any()          # edge found at the step
    assert not edges[:, :10].any()        # nothing in the flat area


def test_unknown_detector_is_rejected():
    with pytest.raises(ValueError):
        detect_edges(np.zeros((8, 8), np.uint8), "nope")


def test_highlighter_finds_moving_object_and_keeps_shape():
    frames, masks = make_scene("human", n_frames=20, seed=3)
    hl = MotionHighlighter(Params(diff_thresh=15, frame_gap=2))
    hits = 0
    for frame, truth in zip(frames, masks):
        out, mask, _ = hl.process(frame)
        assert out.shape == frame.shape
        hits += int(((mask > 0) & (truth > 0)).sum())
    assert hits > 0


def test_morphology_reduces_false_alarms_on_static_scene():
    frames, _ = make_scene("static", n_frames=15, seed=4)

    def flagged(params):
        hl = MotionHighlighter(params)
        return sum(int((hl.process(f)[1] > 0).sum()) for f in frames)

    noisy = flagged(Params(blur_ksize=0, use_clahe=False, use_morph=False, diff_thresh=8))
    cleaned = flagged(Params(blur_ksize=0, use_clahe=False, use_morph=True, diff_thresh=8, dilate_iter=0))
    assert cleaned < noisy
