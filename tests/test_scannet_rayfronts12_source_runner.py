import importlib.util
from pathlib import Path


def load_runner():
    path = Path(__file__).parents[1] / "scripts/run-scannet-rayfronts12-source-benchmark.py"
    spec = importlib.util.spec_from_file_location("rayfronts12_source_runner", path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def test_rayfronts_source_protocol_is_fixed_step_11(tmp_path):
    runner = load_runner()
    scene = tmp_path / "scene"
    for directory, suffix in (("color", ".jpg"), ("depth", ".png"), ("pose", ".txt")):
        target = scene / directory
        target.mkdir(parents=True)
        for frame_id in range(27):
            (target / (str(frame_id) + suffix)).touch()
    assert runner.RAYFRONTS_FRAME_SKIP == 10
    assert runner.RAYFRONTS_STEP == 11
    available = runner.common_frame_ids(scene)
    assert list(range(available[0], available[-1] + 1, runner.RAYFRONTS_STEP)) == [0, 11, 22]


def test_common_frames_require_all_modalities(tmp_path):
    runner = load_runner()
    scene = tmp_path / "scene"
    for directory, suffix, ids in (
        ("color", ".jpg", (0, 1, 2)),
        ("depth", ".png", (0, 2)),
        ("pose", ".txt", (0, 1, 2)),
    ):
        target = scene / directory
        target.mkdir(parents=True)
        for frame_id in ids:
            (target / (str(frame_id) + suffix)).touch()
    assert runner.common_frame_ids(scene) == [0, 2]
