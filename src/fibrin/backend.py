"""PEP 517 and PEP 660 build hooks for downstream projects."""

from __future__ import annotations

from pathlib import Path

from .distribution import prepare_metadata, sdist, wheel
from .errors import FibrinError
from .project import Project
from .toolchain import Target


def _options(config_settings: dict | None, editable: bool) -> dict[str, bool]:
    result = {"release": not editable}
    for name, value in (config_settings or {}).items():
        key = name.removeprefix("--")
        if key not in {"release", "strip", "offline", "verbose"}:
            continue
        if isinstance(value, list):
            value = value[-1]
        token = str(value).lower()
        if token not in ("1", "yes", "true", "on", "0", "no", "false", "off"):
            raise FibrinError(f"{name} must be a boolean")
        result[key] = token in ("1", "yes", "true", "on")
    return result


def get_requires_for_build_wheel(config_settings=None):
    return []


get_requires_for_build_editable = get_requires_for_build_wheel
get_requires_for_build_sdist = get_requires_for_build_wheel


def prepare_metadata_for_build_wheel(metadata_directory, config_settings=None):
    return prepare_metadata(Project.load(), Target.detect(), Path(metadata_directory))


prepare_metadata_for_build_editable = prepare_metadata_for_build_wheel


def _build(wheel_directory, config_settings, metadata_directory, editable):
    return wheel(
        Project.load(),
        Target.detect(),
        Path(wheel_directory),
        editable=editable,
        metadata_directory=Path(metadata_directory) if metadata_directory else None,
        **_options(config_settings, editable),
    ).name


def build_wheel(wheel_directory, config_settings=None, metadata_directory=None):
    return _build(wheel_directory, config_settings, metadata_directory, False)


def build_editable(wheel_directory, config_settings=None, metadata_directory=None):
    return _build(wheel_directory, config_settings, metadata_directory, True)


def build_sdist(sdist_directory, config_settings=None):
    return sdist(Project.load(), Path(sdist_directory)).name
