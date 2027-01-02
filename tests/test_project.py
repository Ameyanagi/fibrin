import tomllib
from pathlib import Path

import pytest

from fibrin import __version__, backend
from fibrin.errors import FibrinError
from fibrin.project import Project, contained
from fibrin.scaffold import create


def test_version_pins_match_the_packaged_backend():
    root = Path(__file__).resolve().parents[1]
    metadata = tomllib.loads((root / "pyproject.toml").read_text(encoding="utf-8"))
    assert metadata["project"]["version"] == __version__
    projects = [
        root / "benchmarks/pyproject.toml",
        *(root / "examples").glob("*/pyproject.toml"),
        *(root / "tests/fixtures").glob("*/pyproject.toml"),
    ]
    for path in projects:
        config = tomllib.loads(path.read_text(encoding="utf-8"))
        assert config["build-system"]["requires"] == [f"fibrin=={__version__}"], path


def test_new_and_init_do_not_replace_sources(tmp_path):
    root = tmp_path / "demo-app"
    root.mkdir()
    (root / "README.md").write_text("# Existing project\n")
    with pytest.raises(FibrinError, match="already exists"):
        create(root)
    create(root, init=True, mixed=True)
    assert (root / "README.md").read_text() == "# Existing project\n"
    assert Project.load(root).module == "demo_app._native"
    assert Project.load(root / "pyproject.toml").dist_name == "demo_app"
    (root / "src/lib.blood").write_text("user work")
    (root / "pyproject.toml").unlink()
    with pytest.raises(FibrinError, match="refusing to replace"):
        create(root, init=True)
    assert not (root / "pyproject.toml").exists()
    assert (root / "src/lib.blood").read_text() == "user work"


@pytest.mark.parametrize(
    ("setting", "error"),
    [
        ('source = "../shared"', "project-relative"),
        ('python-source = "/other"', "project-relative"),
        ('module-name = "import.lib"', "module-name component"),
        ('module-name = "nested..lib"', "module-name component"),
        ('namespace = "py.other"', "reserved"),
        ('namespace = "123"', "namespace"),
        ('explicit = "yes"', "bool"),
        ('rich-errors = "yes"', "bool"),
        ('toolchain = "latest"', "toolchain"),
        ('test-runner = "maybe"', "test-runner"),
        ('include = ["../private/*"]', "project-relative"),
        ("include = [1]", "glob strings"),
        ('native-inputs = ["../private/*.inc"]', "project-relative"),
        ("native-inputs = [1]", "glob strings"),
        ('native-inputs = ["extra/*.bin"]', "requires manifest-path"),
        ('manifest-path = "missing"', "package.blood"),
        ("unrecognized = 42", "unknown"),
        ('compatibility = "fake"', "invalid compatibility"),
    ],
)
def test_bad_settings(tmp_path, setting, error):
    root = create(tmp_path / "demo")
    config = root / "pyproject.toml"
    config.write_text(config.read_text().split("[tool.fibrin]")[0] + f"[tool.fibrin]\n{setting}\n")
    with pytest.raises(FibrinError, match=error):
        Project.load(root)


@pytest.mark.parametrize("field", ["readme", "license"])
@pytest.mark.parametrize("symlink", [False, True])
def test_metadata_cannot_read_outside_project(tmp_path, field, symlink):
    root = tmp_path / "demo"
    root.mkdir()
    outside = tmp_path / "outside.md"
    outside.write_text("do not package")
    if symlink:
        (root / "link.md").symlink_to(outside)
    relative = "link.md" if symlink else "../outside.md"
    (root / "pyproject.toml").write_text(
        f'[project]\nname = "demo"\nversion = "1.0"\n{field} = {{file = "{relative}"}}\n'
    )
    with pytest.raises(FibrinError, match="project"):
        Project.load(root)


def test_sources_and_symlinks(tmp_path):
    root = create(tmp_path / "demo")
    p = Project.load(root)
    src = p.source
    (src / ".hidden").mkdir()
    (src / ".hidden/ignore.blood").write_text("not a public source")
    (src / "package.blood").write_text("manifest")
    assert p.sources == [src / "lib.blood"]
    (tmp_path / "private.blood").write_text("outside project")
    (src / "outside.blood").symlink_to(tmp_path / "private.blood")
    with pytest.raises(FibrinError, match="leaves"):
        _ = p.sources
    (root / "python").write_text("file")
    with pytest.raises(FibrinError, match="dedicated"):
        _ = p.python_files
    with pytest.raises(FibrinError, match="project-relative"):
        contained(root, Path(r"..\outside"))


def test_backend_settings(monkeypatch, tmp_path):
    root = create(tmp_path / "demo")
    monkeypatch.chdir(root)
    options = {"--release": ["no", "true"], "strip": "1", "offline": "on"}
    assert backend._options(options, True) == {"release": True, "strip": True, "offline": True}
    assert backend._project({"abi3": "3.12"}).abi3 == "3.12"
    assert backend._project({"--abi3": "false"}).abi3 is False
    assert backend.get_requires_for_build_editable({"compatibility": "manylinux"}) == []
    assert backend.get_requires_for_build_sdist() == []
    with pytest.raises(FibrinError, match="boolean"):
        backend._options({"verbose": "maybe"}, False)
    with pytest.raises(FibrinError, match="needs a value"):
        backend._options({"strip": []}, False)
