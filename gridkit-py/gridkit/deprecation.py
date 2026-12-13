"""Utilities to control GridKit's deprecation warnings."""

import os
import warnings

_ENV_VAR = "GRIDKIT_DEPRECATION_WARNINGS"
_ENV_VAR_ALIASES = (
    _ENV_VAR,
    "GRIDKIT_DISABLE_DEPRECATION_WARNINGS",
    "GRIDKIT_SUPPRESS_DEPRECATION_WARNINGS",
    "GRIDKIT_SUPPRESS_WARNINGS",
    "GRIDKIT_WARNINGS",
)

_warnings_override = None


def _parse_env_value(value):
    return value.strip().lower() not in (
        "0",
        "false",
        "no",
        "off",
        "disable",
        "disabled",
    )


def _env_warnings_enabled():
    for key in _ENV_VAR_ALIASES:
        value = os.environ.get(key)
        if value is not None:
            return _parse_env_value(value)
    return True


def get_deprecation_warnings() -> bool:
    """Return whether GridKit emits deprecation warnings.

    By default deprecation warnings are enabled. They can be disabled with
    :func:`.set_deprecation_warnings` or by setting the environment variable
    ``GRIDKIT_DEPRECATION_WARNINGS=0`` before importing or using GridKit.

    Returns
    -------
    `bool`
        ``True`` if deprecation warnings are enabled, ``False`` otherwise.
    """
    if _warnings_override is not None:
        return _warnings_override
    return _env_warnings_enabled()


def set_deprecation_warnings(enabled: bool | None = None) -> None:
    """Enable or disable GridKit's deprecation warnings.

    Use this after reviewing the warnings to silence them for the rest of the
    session. The warning can also be suppressed with the environment variable
    ``GRIDKIT_DEPRECATION_WARNINGS=0``.

    Parameters
    ----------
    enabled: `bool` (optional)
        ``False`` disables GridKit's deprecation warnings and ``True`` enables
        them. Pass ``None`` to restore the default, which is enabled unless
        ``GRIDKIT_DEPRECATION_WARNINGS`` is set to a false-like value.
        Default: None.

    Raises
    ------
    TypeError
        If ``enabled`` is not a boolean or ``None``.
    """
    if enabled is not None and not isinstance(enabled, bool):
        raise TypeError(f"'enabled' must be a boolean or None, got {type(enabled)}")
    global _warnings_override
    _warnings_override = enabled


def warn_deprecated(message, stacklevel=2):
    """Emit a :class:`DeprecationWarning` unless the user disabled them."""
    if get_deprecation_warnings():
        warnings.warn(message, DeprecationWarning, stacklevel=stacklevel + 1)
