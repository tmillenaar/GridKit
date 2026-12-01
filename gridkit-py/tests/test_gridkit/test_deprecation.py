import warnings

import numpy
import pytest

import gridkit
from gridkit import BoundedRectGrid, RectGrid
from gridkit.deprecation import get_deprecation_warnings, set_deprecation_warnings


@pytest.fixture(autouse=True)
def reset_deprecation_warnings():
    set_deprecation_warnings(None)
    yield
    set_deprecation_warnings(None)


def test_bounded_grid_init_warns():
    with pytest.warns(DeprecationWarning, match="DataTile"):
        BoundedRectGrid(numpy.arange(9).reshape(3, 3), bounds=(0, 0, 3, 3))


def test_removed_functions_warn():
    with pytest.warns(DeprecationWarning, match="DataTile"):
        RectGrid(dx=1, dy=1).to_bounded((0, 0, 2, 2))
    with pytest.warns(DeprecationWarning, match="total_bounds"):
        gridkit.total_bounds(
            [BoundedRectGrid(numpy.arange(9).reshape(3, 3), bounds=(0, 0, 3, 3))]
        )


def test_bounded_method_with_successor_warns():
    grid = BoundedRectGrid(numpy.arange(9).reshape(3, 3), bounds=(0, 0, 3, 3))
    with pytest.warns(DeprecationWarning, match="DataTile.crop"):
        grid.crop((0, 0, 2, 2))


def test_set_deprecation_warnings(monkeypatch):
    monkeypatch.delenv("GRIDKIT_DEPRECATION_WARNINGS", raising=False)
    set_deprecation_warnings(False)
    assert get_deprecation_warnings() is False

    with warnings.catch_warnings(record=True) as records:
        warnings.simplefilter("always")
        BoundedRectGrid(numpy.arange(9).reshape(3, 3), bounds=(0, 0, 3, 3))
    assert not [
        record
        for record in records
        if issubclass(record.category, DeprecationWarning)
        and "BoundedRectGrid is deprecated" in str(record.message)
    ]


def test_deprecation_warnings_env_var(monkeypatch):
    monkeypatch.setenv("GRIDKIT_DEPRECATION_WARNINGS", "0")
    assert get_deprecation_warnings() is False

    with warnings.catch_warnings(record=True) as records:
        warnings.simplefilter("always")
        BoundedRectGrid(numpy.arange(9).reshape(3, 3), bounds=(0, 0, 3, 3))
    assert not [
        record
        for record in records
        if issubclass(record.category, DeprecationWarning)
        and "BoundedRectGrid is deprecated" in str(record.message)
    ]
