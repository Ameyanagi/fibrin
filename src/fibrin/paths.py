"""Select inputs within a project without following paths outside its root."""

from pathlib import Path

from .errors import FibrinError

IGNORED = {
    ".git",
    ".hg",
    ".svn",
    ".venv",
    "venv",
    ".fibrin",
    "build",
    "dist",
    "__pycache__",
    ".tox",
    ".nox",
    "node_modules",
}


def ignored(path: Path, *, source: bool = False) -> bool:
    if source:
        # A package can legitimately contain build/, dist/ or venv/.
        return any(
            part.startswith(".") or part == "__pycache__" or part.endswith(".egg-info")
            for part in path.parts
        )
    return any(
        part in IGNORED or part.startswith(".") or part.endswith(".egg-info") for part in path.parts
    )


def contained(root: Path, path: Path) -> Path:
    """Reject absolute names, traversal and symlink targets outside the project."""
    if path.is_absolute() or ".." in path.parts or "\\" in str(path):
        raise FibrinError(f"expected a project-relative path, got {path}")
    try:
        actual = (root / path).resolve()
    except (OSError, RuntimeError, ValueError) as exc:
        raise FibrinError(f"invalid project path {path}: {exc}") from exc
    if not actual.is_relative_to(root.resolve()):
        raise FibrinError(f"path leaves the project directory: {path}")
    return root / path


def files(root: Path, directory: Path, pattern: str = "*", *, source: bool = False) -> list[Path]:
    if directory.is_file():
        return [contained(root, directory.relative_to(root))]
    found = []
    if directory.exists():
        for path in sorted(directory.rglob(pattern)):
            relative = path.relative_to(directory)
            if ignored(relative, source=source) or not path.is_file():
                continue
            found.append(contained(root, path.relative_to(root)))
    return found
