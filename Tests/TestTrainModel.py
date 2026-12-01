import numpy as np

from TrainModel import split_train_val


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
