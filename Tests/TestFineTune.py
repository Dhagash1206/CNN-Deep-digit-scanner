import numpy as np
from PIL import Image

from FineTune import FEEDBACK_REPEATS, MNIST_PER_SAMPLE, load_feedback, make_finetune_dataset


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


def _labels_and_shapes(dataset):
    labels, shapes = [], set()
    for images, batch_labels in dataset:
        labels.extend(batch_labels.numpy().tolist())
        shapes.add(tuple(images.shape[1:]))
    return np.array(labels), shapes


def test_finetune_dataset_mixes_repeats_with_mnist():
    # Digit 9 marks corrections and 0 marks MNIST, so each source can be counted in the mix.
    x_feedback = np.zeros((2, 28, 28, 1), dtype="float32")
    y_feedback = np.array([9, 9])
    x_mnist = np.zeros((500, 28, 28, 1), dtype="float32")
    y_mnist = np.zeros(500, dtype="int64")
    labels, shapes = _labels_and_shapes(make_finetune_dataset(x_feedback, y_feedback, x_mnist, y_mnist))
    assert np.sum(labels == 9) == 2 * FEEDBACK_REPEATS
    assert np.sum(labels == 0) == 2 * MNIST_PER_SAMPLE
    assert shapes == {(28, 28, 1)}


def test_finetune_dataset_caps_mnist_at_available_images():
    x_feedback = np.zeros((2, 28, 28, 1), dtype="float32")
    y_feedback = np.array([9, 9])
    x_mnist = np.zeros((10, 28, 28, 1), dtype="float32")
    y_mnist = np.zeros(10, dtype="int64")
    labels, _ = _labels_and_shapes(make_finetune_dataset(x_feedback, y_feedback, x_mnist, y_mnist))
    assert np.sum(labels == 0) == 10
