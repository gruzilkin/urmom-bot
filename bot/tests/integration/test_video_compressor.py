import shutil
from pathlib import Path
from typing import Callable

import pytest

from null_telemetry import NullTelemetry
from video_compressor import VideoCompressor, VideoInfo

FIXTURES_DIR = Path(__file__).parent / "fixtures"
LETTERBOXED_PATH = FIXTURES_DIR / "letterboxed.mp4"
CLEAN_PATH = FIXTURES_DIR / "clean.mp4"

pytestmark = [
    pytest.mark.skipif(
        shutil.which("ffmpeg") is None or shutil.which("ffprobe") is None,
        reason="ffmpeg/ffprobe not found on system",
    ),
    pytest.mark.skipif(not LETTERBOXED_PATH.exists(), reason="letterboxed.mp4 not found"),
    pytest.mark.skipif(not CLEAN_PATH.exists(), reason="clean.mp4 not found"),
]


@pytest.fixture
def letterboxed_data() -> bytes:
    return LETTERBOXED_PATH.read_bytes()


@pytest.fixture
def clean_data() -> bytes:
    return CLEAN_PATH.read_bytes()


@pytest.fixture
def make_compressor(telemetry: NullTelemetry) -> Callable[[int], VideoCompressor]:
    def build(target_size_bytes: int) -> VideoCompressor:
        return VideoCompressor(telemetry=telemetry, target_size_bytes=target_size_bytes)

    return build


async def _probe_bytes(compressor: VideoCompressor, data: bytes, tmp_path: Path) -> VideoInfo:
    video_path = tmp_path / "video.mp4"
    video_path.write_bytes(data)
    return await compressor._probe(str(video_path))


async def test_probe_fixture(
    make_compressor: Callable[[int], VideoCompressor], letterboxed_data: bytes, tmp_path: Path
) -> None:
    compressor = make_compressor(10 * 1024 * 1024)
    info = await _probe_bytes(compressor, letterboxed_data, tmp_path)

    assert info.width == 960
    assert info.height == 960
    assert info.fps == pytest.approx(30, abs=1)
    assert info.duration == pytest.approx(37.5, abs=0.5)


async def test_analyze_crop_detects_letterbox(
    make_compressor: Callable[[int], VideoCompressor], letterboxed_data: bytes
) -> None:
    compressor = make_compressor(10 * 1024 * 1024)
    crop = await compressor.analyze_crop(letterboxed_data)

    assert crop is not None
    assert crop.w == 960
    assert crop.h == 704
    assert crop.x == 0
    assert crop.y == 128
    assert crop.pixel_reduction > 0.20


async def test_compress_crop_and_scale(
    make_compressor: Callable[[int], VideoCompressor], letterboxed_data: bytes, tmp_path: Path
) -> None:
    target = 3 * 1024 * 1024
    compressor = make_compressor(target)
    result = await compressor.compress(letterboxed_data, "fixture.mp4")

    assert result is not None, "Expected successful compression with crop+scale"
    assert len(result) <= target

    info = await _probe_bytes(compressor, result, tmp_path)
    assert info.width < 960, "Expected width to be scaled down"
    assert info.height < 704, "Expected height to be scaled down from cropped content"


async def test_compress_crop_only(
    make_compressor: Callable[[int], VideoCompressor], letterboxed_data: bytes, tmp_path: Path
) -> None:
    target = 10 * 1024 * 1024
    compressor = make_compressor(target)
    result = await compressor.compress(letterboxed_data, "fixture.mp4")

    assert result is not None, "Expected successful compression with crop only"
    assert len(result) <= target

    info = await _probe_bytes(compressor, result, tmp_path)
    assert info.width == 960, "Expected width unchanged (crop only)"
    assert info.height == 704, "Expected height to match cropped content (bars removed)"


async def test_compress_quality_too_low(
    make_compressor: Callable[[int], VideoCompressor], letterboxed_data: bytes
) -> None:
    target = 500 * 1024
    compressor = make_compressor(target)
    result = await compressor.compress(letterboxed_data, "fixture.mp4")

    assert result is None, "Expected None when quality would be too low"


async def test_compress_no_crop_no_scale(
    make_compressor: Callable[[int], VideoCompressor], clean_data: bytes, tmp_path: Path
) -> None:
    target = 10 * 1024 * 1024
    compressor = make_compressor(target)
    result = await compressor.compress(clean_data, "clean.mp4")

    assert result is not None, "Expected successful compression with no crop or scale"
    assert len(result) <= target

    info = await _probe_bytes(compressor, result, tmp_path)
    assert info.width == 960, "Expected width unchanged"
    assert info.height == 704, "Expected height unchanged"


async def test_compress_scale_only(
    make_compressor: Callable[[int], VideoCompressor], clean_data: bytes, tmp_path: Path
) -> None:
    target = 3 * 1024 * 1024
    compressor = make_compressor(target)
    result = await compressor.compress(clean_data, "clean.mp4")

    assert result is not None, "Expected successful compression with scale only"
    assert len(result) <= target

    info = await _probe_bytes(compressor, result, tmp_path)
    assert info.width < 960, "Expected width to be scaled down"
    assert info.height < 704, "Expected height to be scaled down"
