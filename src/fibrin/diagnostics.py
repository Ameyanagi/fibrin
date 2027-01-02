"""Map temporary Blood compiler paths back to the sources an author edits."""

from __future__ import annotations

import re
from dataclasses import dataclass, field
from pathlib import Path


@dataclass
class SourceMap:
    root: Path
    namespace: str
    files: dict[str, tuple[Path, int]] = field(default_factory=dict)
    symbols: dict[str, str] = field(default_factory=dict)
    generated: dict[int, str] = field(default_factory=dict)

    def track(self, staged: Path, original: Path, offset: int, *bases: Path) -> None:
        for name in [staged, *(staged.relative_to(p) for p in bases)]:
            self.files[name.as_posix()] = original, offset
            self.files[str(name)] = original, offset

    def declaration(self, name: str) -> str | None:
        staged = self.symbols.get(name)
        if not staged or staged not in self.files:
            return None
        path, _ = self.files[staged]
        label = path.relative_to(self.root).as_posix()
        short = name.removeprefix(self.namespace + ".")
        decl = re.compile(r"(?:fn|struct|const|enum)\s+" + re.escape(short) + r"\b")
        for number, line in enumerate(path.read_text(encoding="utf-8").splitlines(), 1):
            if decl.search(line.replace("r#", "")) and not line.lstrip().startswith("//"):
                return f"{label}:{number}"
        return label

    def describe(self, symbol: str, text: str) -> str:
        origin = self.declaration(symbol)
        return f"{origin} ({symbol}): {text}" if origin else text

    def adapters(self, source: Path, symbols: list[str]) -> None:
        current = ""
        for number, line in enumerate(source.read_text(encoding="utf-8").splitlines(), 1):
            if match := re.match(r"// fibrin binding (\d+)$", line):
                current = symbols[int(match[1])].replace("r#", "")
            if line == "// end bindings":
                break
            if current:
                self.generated[number] = current

    def rewrite(self, message: str) -> str:
        if not self.files:
            return message
        offsets = 0
        paths = "|".join(re.escape(name) for name in sorted(self.files, key=len, reverse=True))
        location = re.compile(rf"({paths})(?::(\d+))?")
        generated = re.compile(r"[\w./\\-]*fibrin_bindings\.blood:(\d+)(?::\d+)?")

        def original(m: re.Match[str]) -> str:
            nonlocal offsets
            path, offsets = self.files[m[1]]
            name = path.relative_to(self.root).as_posix()
            return f"{name}:{max(1, int(m[2]) - offsets)}" if m[2] else name

        def binding(m: re.Match[str]) -> str:
            nonlocal offsets
            offsets = 0
            symbol = self.generated.get(int(m[1]))
            if not symbol or not (source := self.declaration(symbol)):
                return m[0]
            return f"{source} (binding for {symbol})"

        lines = []
        for line in message.splitlines():
            line = generated.sub(binding, location.sub(original, line))
            if offsets:
                line = re.sub(
                    r"^(\s*)(\d+)(\s*\|)",
                    lambda m: f"{m[1]}{max(1, int(m[2]) - offsets)}{m[3]}",
                    line,
                )
            lines.append(line)
        return "\n".join(lines)
