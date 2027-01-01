"""PEP 517 and PEP 660 build hooks for downstream projects."""

from __future__ import annotations

import sys
from dataclasses import replace
from pathlib import Path

from .distribution import prepare_metadata, sdist, wheel
from .errors import FibrinError
from .portability import REQUIREMENTS, validate_policy
from .project import Project
from .toolchain import Target


def _settings(config_settings: dict | None) -> dict[str, str]:
    result = {}
    for name, value in (config_settings or {}).items():
        if isinstance(value, list):
            if not value:
                raise FibrinError(f"{name} needs a value")
            value = value[-1]
        result[name.removeprefix("--")] = str(value)
    return result


def _boolean(name: str, value: str) -> bool:
    token = value.lower()
    if token not in ("1", "yes", "true", "on", "0", "no", "false", "off"):
        raise FibrinError(f"{name} must be a boolean")
    return token in ("1", "yes", "true", "on")


def _options(config_settings: dict | None, editable: bool) -> dict[str, bool]:
    result = {"release": not editable}
    for key, value in _settings(config_settings).items():
        if key in {"release", "strip", "offline", "verbose"}:
            result[key] = _boolean(key, value)
    return result


def _project(config_settings: dict | None, editable: bool = False) -> Project:
    project = Project.load()
    settings = _settings(config_settings)
    policy = validate_policy(settings.get("compatibility", project.compatibility))
    if "abi3" in settings:
        abi = settings["abi3"]
        if abi in ("3.11", "3.12", "3.13", "3.14", "3.15", "3.15t"):
            project = replace(project, abi3=abi)
        else:
            project = replace(project, abi3=_boolean("abi3", abi))
    return replace(project, compatibility="native" if editable else policy)


def get_requires_for_build_wheel(config_settings=None):
    if sys.platform == "linux" and _project(config_settings).compatibility not in (
        "native",
        "linux",
    ):
        return list(REQUIREMENTS)
    return []


def get_requires_for_build_editable(config_settings=None):
    return []


get_requires_for_build_sdist = get_requires_for_build_editable


def prepare_metadata_for_build_wheel(metadata_directory, config_settings=None):
    return prepare_metadata(_project(config_settings), Target.detect(), Path(metadata_directory))


def prepare_metadata_for_build_editable(metadata_directory, config_settings=None):
    return prepare_metadata(
        _project(config_settings, editable=True), Target.detect(), Path(metadata_directory)
    )


def _build(wheel_directory, config_settings, metadata_directory, editable):
    return wheel(
        _project(config_settings, editable=editable),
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
