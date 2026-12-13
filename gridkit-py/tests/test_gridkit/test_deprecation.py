import warnings

import pytest

import gridkit
import gridkit.index
from gridkit import GridIndex, RectGrid
from gridkit.deprecation import (
    get_deprecation_warnings,
    set_deprecation_warnings,
    warn_deprecated,
)


@pytest.fixture(autouse=True)
def reset_deprecation_warnings():
    set_deprecation_warnings(None)
    yield
    set_deprecation_warnings(None)


def test_deprecation_warnings_enabled_by_default(monkeypatch):
    monkeypatch.delenv("GRIDKIT_DEPRECATION_WARNINGS", raising=False)
    assert get_deprecation_warnings() is True


def test_deprecation_control_is_exported():
    assert gridkit.get_deprecation_warnings is get_deprecation_warnings
    assert gridkit.set_deprecation_warnings is set_deprecation_warnings


def test_warn_deprecated_when_enabled():
    with pytest.warns(DeprecationWarning, match="controlled warning"):
        warn_deprecated("controlled warning")


def test_set_deprecation_warnings(monkeypatch):
    monkeypatch.delenv("GRIDKIT_DEPRECATION_WARNINGS", raising=False)
    set_deprecation_warnings(False)
    assert get_deprecation_warnings() is False

    with warnings.catch_warnings(record=True) as records:
        warnings.simplefilter("always")
        warn_deprecated("controlled warning")
    assert not [
        record
        for record in records
        if issubclass(record.category, DeprecationWarning)
        and "controlled warning" in str(record.message)
    ]


def test_deprecation_warnings_env_var(monkeypatch):
    monkeypatch.setenv("GRIDKIT_DEPRECATION_WARNINGS", "0")
    assert get_deprecation_warnings() is False

    with warnings.catch_warnings(record=True) as records:
        warnings.simplefilter("always")
        warn_deprecated("controlled warning")
    assert not [
        record
        for record in records
        if issubclass(record.category, DeprecationWarning)
        and "controlled warning" in str(record.message)
    ]


def test_set_deprecation_warnings_restores_default(monkeypatch):
    monkeypatch.delenv("GRIDKIT_DEPRECATION_WARNINGS", raising=False)
    set_deprecation_warnings(False)
    set_deprecation_warnings(None)
    assert get_deprecation_warnings() is True


def test_set_deprecation_warnings_rejects_non_boolean():
    with pytest.raises(TypeError):
        set_deprecation_warnings("no")


def test_retired_apis_are_gone():
    with pytest.raises(TypeError):
        RectGrid(dx=1, dy=1).to_shapely([0, 0], as_multipolygon=True)

    assert not hasattr(GridIndex([[0, 0]]), "_1d_view")
    assert not hasattr(gridkit.index, "_nd_view")
