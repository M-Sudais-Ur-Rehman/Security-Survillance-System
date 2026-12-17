"""Le2i import keeps the non-fall parts of each video as "other" (domain balance for the action model)."""
import importlib.util
from pathlib import Path


def _mod():
    path = Path(__file__).resolve().parents[1] / "scripts" / "import_videos.py"
    spec = importlib.util.spec_from_file_location("import_videos", path)
    m = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(m)
    return m


def test_le2i_labels_keep_everyday_frames(tmp_path):
    m = _mod()
    (tmp_path / "Videos").mkdir()
    (tmp_path / "Annotation_files").mkdir()
    (tmp_path / "Annotation_files" / "video (1).txt").write_text("100\n130\n")
    (tmp_path / "Annotation_files" / "video (2).txt").write_text("0\n0\n")
    f = m.le2i_labels(tmp_path / "Videos" / "video (1).avi")
    assert f(10) == "other"
    assert f(95) is None          # just before the fall: ambiguous, skipped
    assert f(110) == "falling"
    assert f(160) == "lying"
    g = m.le2i_labels(tmp_path / "Videos" / "video (2).avi")
    assert g(50) == "other"
