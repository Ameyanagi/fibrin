"""Keep the repository's relative links useful in a standalone documentation build."""

import re
from pathlib import Path

from mkdocs.exceptions import PluginError
from mkdocs.structure.files import File, InclusionLevel

ROOT = Path(__file__).resolve().parents[1]
SOURCE = re.compile(r"(?<=\]\()\.\./([\w./-]+)(?=\))")
LANG = {".blood": "rust", ".py": "python", ".yml": "yaml", ".toml": "toml"}


def on_files(files, *, config):
    """Render each linked example or test from the exact revision being documented."""
    pages = {}

    def include(match):
        relative = match[1]
        source = (ROOT / relative).resolve()
        if not source.is_relative_to(ROOT) or not source.is_file():
            raise PluginError(f"Missing repository file {relative}")
        name = f"sources/{relative}.md"
        if name not in pages:
            code = source.read_text(encoding="utf-8").rstrip()
            lang = LANG.get(source.suffix, "text")
            pages[name] = (
                "---\nsearch:\n  exclude: true\nhide:\n  - toc\n---\n\n"
                f"# {source.name}\n\n`{relative}`\n\n````{lang}\n{code}\n````\n"
            )
        return name

    for page in files.documentation_pages():
        page.content_string = SOURCE.sub(include, page.content_string)
    for name, text in pages.items():
        files.append(
            File.generated(config, name, content=text, inclusion=InclusionLevel.NOT_IN_NAV)
        )
