import numpy as np

from TrainModel import build_augmenter, build_model, random_stroke_width, save_for_inference, split_train_val


def _indexed_data(count=100):
    # Each image holds its own index, so a split can be traced back to source rows.
    x_data = np.arange(count).reshape(count, 1, 1)
    y_data = np.arange(count) % 10
    return x_data, y_data


def test_split_sizes_follow_fraction():
    x_data, y_data = _indexed_data(100)
    (x_fit, y_fit), (x_val, y_val) = split_train_val(x_data, y_data, val_fraction=0.2)
    assert len(x_fit) == len(y_fit) == 80
    assert len(x_val) == len(y_val) == 20


def test_split_has_no_overlap_and_covers_all_rows():
    x_data, y_data = _indexed_data(100)
    (x_fit, _), (x_val, _) = split_train_val(x_data, y_data)
    fit_ids, val_ids = set(x_fit.ravel()), set(x_val.ravel())
    assert not fit_ids & val_ids
    assert fit_ids | val_ids == set(range(100))


def test_split_keeps_labels_aligned():
    x_data, y_data = _indexed_data(100)
    (x_fit, y_fit), (x_val, y_val) = split_train_val(x_data, y_data)
    assert np.array_equal(x_fit.ravel() % 10, y_fit)
    assert np.array_equal(x_val.ravel() % 10, y_val)


def test_split_is_deterministic_per_seed():
    x_data, y_data = _indexed_data(100)
    first = split_train_val(x_data, y_data, seed=7)[1][0]
    again = split_train_val(x_data, y_data, seed=7)[1][0]
    other = split_train_val(x_data, y_data, seed=8)[1][0]
    assert np.array_equal(first, again)
    assert not np.array_equal(first, other)


def _bar_images(count=4):
    # A vertical bar 4px wide, so thinning and thickening both change the ink total.
    images = np.zeros((count, 28, 28, 1), dtype="float32")
    images[:, 4:24, 12:16, 0] = 1.0
    return images


def test_stroke_width_unchanged_when_probabilities_zero():
    images = _bar_images()
    result = random_stroke_width(images, thin_prob=0.0, thick_prob=0.0).numpy()
    assert np.array_equal(result, images)


def test_stroke_width_always_thin_removes_ink():
    images = _bar_images()
    result = random_stroke_width(images, thin_prob=1.0, thick_prob=0.0).numpy()
    assert result.shape == images.shape
    assert result.sum() < images.sum()


def test_stroke_width_always_thick_adds_ink():
    images = _bar_images()
    result = random_stroke_width(images, thin_prob=0.0, thick_prob=1.0).numpy()
    assert result.shape == images.shape
    assert result.sum() > images.sum()


def test_augmenter_strength_zero_is_identity():
    images = np.random.default_rng(0).random((2, 28, 28, 1)).astype("float32")
    result = build_augmenter(strength=0.0)(images, training=True).numpy()
    assert np.allclose(result, images, atol=1e-5)


def test_augmenter_changes_images_but_keeps_shape():
    images = _bar_images()
    result = build_augmenter()(images, training=True).numpy()
    assert result.shape == images.shape
    assert not np.allclose(result, images)


def test_augmenter_is_inactive_at_inference():
    images = _bar_images()
    result = build_augmenter()(images, training=False).numpy()
    assert np.allclose(result, images)


def test_save_for_inference_drops_optimizer_and_keeps_predictions(tmp_path):
    import tensorflow as tf

    model = build_model()
    images = np.random.default_rng(0).random((8, 28, 28, 1)).astype("float32")
    labels = np.arange(8) % 10
    # One training step so Adam creates its moment variables, as after real training.
    model.fit(images, labels, epochs=1, verbose=0)

    full_path = tmp_path / "full.keras"
    slim_path = tmp_path / "slim.keras"
    model.save(full_path)
    save_for_inference(model, str(slim_path))

    assert slim_path.stat().st_size < full_path.stat().st_size
    loaded = tf.keras.models.load_model(slim_path, compile=False)
    assert getattr(loaded, "optimizer", None) is None
    assert np.allclose(loaded.predict(images, verbose=0), model.predict(images, verbose=0), atol=1e-6)
