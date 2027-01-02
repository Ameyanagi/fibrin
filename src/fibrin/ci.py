"""Generate a small, reviewable consumer workflow from the extension's own metadata."""

from __future__ import annotations

import json
from pathlib import Path

from packaging.specifiers import SpecifierSet
from packaging.version import InvalidVersion, Version

from .errors import FibrinError
from .paths import contained
from .project import Project

_BUILD = """name: Fibrin

on:
  pull_request:
  workflow_dispatch:
  push:
    branches: [main]@TAGS@

permissions:
  contents: read

jobs:
  verify:
    runs-on: ubuntu-24.04
    timeout-minutes: 30
    defaults:
      run:
        working-directory: @DIRECTORY@
    env:
      BLOOD_JOBS: '2'
      BLOOD_CPU: generic
    steps:
      - uses: actions/checkout@d23441a48e516b6c34aea4fa41551a30e30af803 # v6
        with:
          persist-credentials: false
      - uses: actions/setup-python@ece7cb06caefa5fff74198d8649806c4678c61a1 # v6
        with:
          python-version: '@PYTHON@'
      - uses: anomalyco/blood/.github/actions/setup-blood@c28f09053cb2fdabfd3bd6ee6aa8222ad3614309
        with:
          version: '@BLOOD@'
          cache: 'false'
      - name: Install the project's build requirements and test tools
        run: |
          echo "DIST=$RUNNER_TEMP/fibrin-dist" >> "$GITHUB_ENV"
          python -m pip install build pytest numpy twine abi3audit
          python - <<'PY'
          import subprocess, sys, tomllib
          with open("pyproject.toml", "rb") as f:
              requires = tomllib.load(f)["build-system"]["requires"]
          subprocess.check_call([sys.executable, "-m", "pip", "install", *requires])
          PY
      - name: Build an isolated wheel from the source distribution
        run: |
          python -m build --sdist --outdir "$DIST"
          python -m pip wheel --no-deps --no-cache-dir @POLICY@--wheel-dir "$DIST" "$DIST"/*.tar.gz
          python -m twine check --strict "$DIST"/*.whl "$DIST"/*.tar.gz@AUDIT@
      - name: Test a clean consumer outside the source tree
        run: |
          cd "$RUNNER_TEMP"
          python -m venv consumer
          consumer/bin/python -m pip install "$DIST"/*.whl
          consumer/bin/python -I -c 'import @MODULE@'
      - name: Verify Blood and Python
        run: |
          python -m pip install "$DIST"/*.whl
          fibrin verify --release@BINDINGS@
"""

_RELEASE = """      - name: Check the release tag
        if: startsWith(github.ref, 'refs/tags/v') && github.event_name == 'push'
        run: |
          python - <<'PY'
          import os, tomllib
          with open("pyproject.toml", "rb") as f:
              version = tomllib.load(f)["project"]["version"]
          if os.environ["GITHUB_REF_NAME"] != "v" + version:
              raise SystemExit(f"Expected tag v{version}")
          PY
      - uses: actions/upload-artifact@cf430e030ddbb5b0abf93d22962f4752f3646cd9 # v7
        if: startsWith(github.ref, 'refs/tags/v') && github.event_name == 'push'
        with:
          name: distribution
          path: ${{ runner.temp }}/fibrin-dist
          if-no-files-found: error
          retention-days: 1

  publish:
    needs: verify
    if: startsWith(github.ref, 'refs/tags/v') && github.event_name == 'push'
    runs-on: ubuntu-24.04
    environment: pypi
    permissions:
      id-token: write
    steps:
      - uses: actions/download-artifact@9000827ccba6bdab643e8b6fd33ac0654aef8333 # v8
        with:
          name: distribution
          path: dist
      - uses: pypa/gh-action-pypi-publish@aef6c9b6e301dc803e1bc9133e9ce67ae9b0906b # v1
"""


def _patch_range(minor: str, requires: SpecifierSet | None) -> str | None:
    """Translate the allowed stable patches of one minor to setup-python's semver."""
    if not requires:
        return minor
    # A constraint can only change truth value at its named patch or the next
    # one. Test these boundaries with PEP 440, without guessing a patch ceiling.
    boundaries = {0}
    for spec in requires:
        try:
            version = Version(spec.version.removesuffix(".*"))
        except InvalidVersion:
            # An arbitrary equality (===) to a non-version cannot match CPython.
            return None
        if f"{version.major}.{version.minor}" == minor:
            boundaries.update((version.micro, version.micro + 1))

    ranges = []
    start = None
    for patch in sorted(boundaries):
        if requires.contains(f"{minor}.{patch}"):
            if start is None:
                start = patch
        elif start is not None:
            if patch == start + 1:
                ranges.append(f"{minor}.{start}")
            else:
                ranges.append(f">={minor}.{start} <{minor}.{patch}")
            start = None
    if start is not None:
        ranges.append(minor if start == 0 else f"~{minor}.{start}")
    return " || ".join(ranges) or None


def generate_ci(
    project: Project,
    out: Path | None = None,
    stdout: bool = False,
    publish: bool = False,
    bindings: bool = True,
) -> str:
    root = next(
        (p for p in (project.root, *project.root.parents) if (p / ".git").exists()), project.root
    )
    directory = project.root.relative_to(root).as_posix()
    if "${{" in directory or any(ord(c) < 32 for c in directory):
        raise FibrinError("the project directory cannot be represented in a GitHub workflow")
    requires = project.metadata.requires_python
    minimum = project.abi3.rstrip("t") if isinstance(project.abi3, str) else "3.11"
    for minor in ("3.14", "3.15", "3.13", "3.12", "3.11"):
        if minor >= minimum and (version := _patch_range(minor, requires)):
            break
    else:
        raise FibrinError(
            f"no supported CI interpreter satisfies Python {requires} and ABI {minimum}"
        )
    workflow = (
        _BUILD.replace("@TAGS@", "\n    tags: ['v*']" if publish else "")
        .replace("@PYTHON@", version)
        .replace("@BLOOD@", project.toolchain)
        .replace("@MODULE@", project.module)
        .replace("@BINDINGS@", " --bindings" if bindings else "")
        .replace(
            "@AUDIT@",
            '\n          abi3audit --strict "$DIST"/*.whl' if project.abi3 is not False else "",
        )
        .replace("@POLICY@", "-Ccompatibility=pypi " if publish else "")
        .replace("@DIRECTORY@", json.dumps(directory, ensure_ascii=False))
    )
    if publish:
        workflow += _RELEASE
    if stdout:
        return workflow
    path = out or contained(root, Path(".github/workflows/fibrin.yml"))
    path.parent.mkdir(parents=True, exist_ok=True)
    try:
        with path.open("x", encoding="utf-8") as stream:
            stream.write(workflow)
    except FileExistsError as exc:
        raise FibrinError(
            f"refusing to replace {path}. Use --stdout to review an updated workflow"
        ) from exc
    return f"Created {path}\n"
