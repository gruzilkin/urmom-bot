from video_compressor import _CROP_MIN_FRAMES, _filter_crop_outliers


def test_stable_frames_returns_single_value() -> None:
    tuples = [(704, 480, 12, 418)] * 100
    result = _filter_crop_outliers(tuples)

    assert result == [(704, 480, 12, 418)]


def test_frames_at_threshold_kept() -> None:
    base = [(704, 492, 12, 418)] * 100
    borderline = [(704, 496, 12, 415)] * _CROP_MIN_FRAMES

    result = _filter_crop_outliers(base + borderline)

    assert len(result) == 2
    assert (704, 492, 12, 418) in result
    assert (704, 496, 12, 415) in result


def test_mixed_frequencies() -> None:
    common_a = [(700, 490, 12, 420)] * 50
    common_b = [(702, 492, 10, 418)] * 30
    rare = [(718, 906, 0, 0)] * 3

    result = _filter_crop_outliers(common_a + common_b + rare)

    assert len(result) == 2
    assert (700, 490, 12, 420) in result
    assert (702, 492, 10, 418) in result
