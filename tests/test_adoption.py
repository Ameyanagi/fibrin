import shutil
import subprocess
from pathlib import Path

import pytest

from fibrin.ci import generate_ci
from fibrin.cli import main
from fibrin.errors import FibrinError
from fibrin.project import Project
from fibrin.scaffold import create, plan


@pytest.fixture
def host(tmp_path):
    root = tmp_path / "app"
    root.mkdir()
    (root / ".git").mkdir()
    (root / "pyproject.toml").write_text(
        '[project]\nname = "Sound.Kit"\nversion = "0.1.2"\n'
        '[build-system]\nrequires = ["setuptools"]\nbuild-backend = "setuptools.build_meta"\n'
    )
    return root


def test_adopt_a_python_project_without_rewriting_it(host, capsys):
    config = host / "pyproject.toml"
    original = config.read_bytes()
    args = ["init", str(host)]
    assert main([*args, "--dry-run"]) == 0
    preview = capsys.readouterr().out
    assert "import sound_kit_native" in preview
    assert sorted(p.name for p in host.iterdir()) == [".git", "pyproject.toml"]
    assert main(args) == 0
    native = host / "native"
    assert config.read_bytes() == original
    assert (native / "pyproject.toml").read_text() in preview
    assert Project.load(native).module == "sound_kit_native"
    assert main(args) == 1
    assert "unused" in capsys.readouterr().err
    assert main(["verify", str(native), "--bindings", "--trials", "4"]) == 0


def test_mixed_companion_and_new_project_preview(host, capsys):
    path = host / "custom" / "ext"
    args = ["init", str(host), "--native-dir", "custom/ext", "--mixed", "--name", "fast"]
    assert main(args) == 0
    assert Project.load(path).module == "fast._native"
    assert main(["new", str(host / "another"), "--dry-run"]) == 0
    assert not (host / "another").exists()
    assert "import another" in capsys.readouterr().out


@pytest.mark.parametrize("subdir", ["../escape", ".", "linked/sub", "pyproject.toml/x"])
def test_companion_directory_must_be_new_and_local(host, subdir):
    (host / "linked").symlink_to(host, target_is_directory=True)
    with pytest.raises(FibrinError):
        plan(host, init=True, native_dir=Path(subdir))
    assert not (host / "sub").exists()


def test_reject_bad_metadata_and_existing_backends(host):
    for value in (
        "[broken",
        "project = 1",
        "[tool.fibrin]",
        '[build-system]\nbuild-backend="fibrin.backend"',
    ):
        (host / "pyproject.toml").write_text(value)
        with pytest.raises(FibrinError):
            plan(host, init=True)
        assert not (host / "native").exists()


@pytest.mark.parametrize("publish", [False, True])
def test_ci_preview_and_exclusive_create(host, capsys, publish):
    path = create(host, init=True)
    workflow = host / ".github/workflows/fibrin.yml"
    args = ["generate-ci", str(path)] + (["--publish"] if publish else [])
    assert main([*args, "--stdout"]) == 0
    preview = capsys.readouterr().out
    assert not workflow.exists()
    assert 'working-directory: "native"' in preview
    assert "import sound_kit_native" in preview
    assert "fibrin verify --release --bindings" in preview
    assert "abi3audit --strict" in preview
    assert "python -m build --sdist" in preview
    assert "pip wheel --no-deps --no-cache-dir" in preview
    assert "persist-credentials: false" in preview
    for token in (
        "id-token: write",
        "pypi-publish@",
        "upload-artifact@",
        "GITHUB_REF_NAME",
        "-Ccompatibility=pypi",
        "refs/tags/v",
    ):
        assert (token in preview) == publish
    assert main(args) == 0
    assert workflow.read_text() == preview
    if shutil.which("actionlint"):
        subprocess.run(["actionlint", workflow], check=True)
    assert main(["generate-ci", str(path), "--no-bindings"]) == 1
    assert workflow.read_text() == preview


def test_ci_matches_python_floor_and_abi(host, tmp_path):
    path = create(host, init=True)
    config = path / "pyproject.toml"
    config.write_text(config.read_text().replace('">=3.11"', '"~=3.12.0"') + "abi3 = false\n")
    target = tmp_path / "build.yml"
    assert main(["generate-ci", str(path), "-o", str(target), "--no-bindings"]) == 0
    text = target.read_text()
    assert "python-version: '3.12'" in text
    assert "--bindings" not in text
    assert "abi3audit --strict" not in text
    config.write_text(config.read_text().replace("false", '"3.15t"'))
    with pytest.raises(FibrinError, match="interpreter"):
        generate_ci(Project.load(path), stdout=True)


@pytest.mark.parametrize(
    ("requires", "expected"),
    [
        (">=3.12.1,<3.13", "~3.12.1"),
        ("==3.13.6", "3.13.6"),
        (">3.12.2,<=3.12.5", ">=3.12.3 <3.12.6"),
        ("~=3.12.0,!=3.12.2", ">=3.12.0 <3.12.2 || ~3.12.3"),
        (">=3.11,!=3.14.*", "3.15"),
        (">=3.12.1,<3.12.2,!=3.12.1", None),
    ],
)
def test_ci_respects_python_patch_constraints(host, requires, expected):
    path = create(host, init=True)
    config = path / "pyproject.toml"
    config.write_text(config.read_text().replace('">=3.11"', f'"{requires}"'))
    project = Project.load(path)
    if expected is None:
        with pytest.raises(FibrinError, match="interpreter"):
            generate_ci(project, stdout=True)
    else:
        assert f"python-version: '{expected}'" in generate_ci(project, stdout=True)
