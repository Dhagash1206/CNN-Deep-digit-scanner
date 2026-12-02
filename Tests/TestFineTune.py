import numpy as np
from PIL import Image

from FineTune import load_feedback


def _save_digit(folder, name, value):
    folder.mkdir(parents=True, exist_ok=True)
    Image.fromarray(np.full((28, 28), value, dtype=np.uint8)).save(folder / name)


def test_load_feedback_empty_directory(tmp_path):
    images, labels = load_feedback(str(tmp_path))
    assert images.shape == (0, 28, 28, 1)
    assert labels.shape == (0,)


def test_load_feedback_reads_label_from_folder(tmp_path):
    _save_digit(tmp_path / "3", "a.png", 255)
    _save_digit(tmp_path / "7", "b.png", 0)
    images, labels = load_feedback(str(tmp_path))
    assert images.shape == (2, 28, 28, 1)
    assert labels.tolist() == [3, 7]
    assert images[0].max() == 1.0 and images[1].max() == 0.0


def test_load_feedback_ignores_stray_files(tmp_path):
    _save_digit(tmp_path / "5", "kept.png", 128)
    (tmp_path / "5" / ".DS_Store").write_bytes(b"")
    (tmp_path / "5" / "notes.txt").write_text("not an image")
    _save_digit(tmp_path / "other", "skipped.png", 128)
    _, labels = load_feedback(str(tmp_path))
    assert labels.tolist() == [5]
