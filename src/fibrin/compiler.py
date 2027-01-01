"""Stage a Blood package, reflect public declarations, and link an extension."""

from __future__ import annotations

import hashlib
import json
import os
import re
import shutil
import sys
import tempfile
from collections.abc import Iterator
from contextlib import contextmanager
from dataclasses import asdict, dataclass, field
from functools import cached_property
from pathlib import Path

from .errors import FibrinError
from .manifest import Layout
from .model import Interface, Module
from .project import TOOLCHAIN, Project, cache_dir
from .toolchain import ROOT, Target, blood_env, blood_executable, link, run

RUNTIME = ROOT / "runtime"
GENERATOR = ROOT / "generator"


def _symbol_batches(names: list[str]) -> Iterator[list[str]]:
    """Amortize compiler startup while keeping argv small on Linux and macOS."""
    batch: list[str] = []
    size = 0
    for name in names:
        cost = len(os.fsencode(name)) + 1
        if batch and size + cost > 32768:
            yield batch
            batch = []
            size = 0
        batch.append(name)
        size += cost
    if batch:
        yield batch


def generator(verbose: bool = False) -> Path:
    """Cache only Fibrin's generator, never executables provided by a project."""
    compiler = blood_executable()
    env = blood_env(TOOLCHAIN, offline=True)
    key = hashlib.sha256()
    key.update(run([compiler, "--version"], cwd=GENERATOR, env=env).encode())
    for name in ("BLOOD_CPU", "BLOOD_TOOLCHAIN"):
        key.update(env[name].encode())
    for path in sorted(GENERATOR.rglob("*.blood")):
        key.update(path.relative_to(GENERATOR).as_posix().encode())
        key.update(path.read_bytes())
    dest = cache_dir() / f"fibrin-gen-{key.hexdigest()[:24]}"
    if not dest.is_file():
        with tempfile.TemporaryDirectory(dir=dest.parent, prefix="generator-") as tmp:
            temp = Path(tmp)
            binary = temp / "fibrin-gen"
            run(
                [
                    compiler,
                    "--db",
                    str(temp / "store"),
                    "build",
                    "fibrin_gen.main",
                    "-o",
                    str(binary),
                ],
                cwd=GENERATOR,
                env=env,
                verbose=verbose,
            )
            os.replace(binary, dest)
    return dest


@dataclass(frozen=True)
class Artifact:
    extension: Path
    stubs: Path
    spec: Module
    tag: str


@dataclass
class Build:
    project: Project
    work: Path
    verbose: bool = False
    release: bool = True
    strip: bool = False
    offline: bool = False
    _generated: Module | None = field(default=None, init=False)
    _compiled: bool = field(default=False, init=False)

    @cached_property
    def layout(self) -> Layout:
        return Layout.resolve(self.project)

    @property
    def package(self) -> Path:
        return self.work / "package" / self.layout.package

    @property
    def source(self) -> Path:
        return self.package / self.layout.source

    def blood(
        self, *args: str, quiet: bool = False, allowed_exit_codes: tuple[int, ...] = ()
    ) -> str:
        project = self.project
        env = blood_env(project.toolchain, self.offline or not project.manifest)
        return run(
            [blood_executable(), "--db", str(self.work / "store"), *args],
            cwd=self.package,
            env=env,
            verbose=self.verbose,
            quiet=quiet,
            allowed_exit_codes=allowed_exit_codes,
        )

    def has_tests(self) -> bool:
        """Distinguish an untested package from a compiler or test discovery error."""
        raw = self.blood("--json", "test", "--list", quiet=True, allowed_exit_codes=(2,))
        report = json.loads(raw)
        if report.get("ok"):
            return bool(report["listed"])
        if report.get("refusals") == [{"name": "", "why": "no matching tests"}]:
            return False
        raise FibrinError(report.get("message") or f"Blood test discovery failed\n{raw}")

    def stage(self) -> None:
        # Keep original sources and compiler stores out of the installed package.
        p = self.project
        self.source.mkdir(parents=True)
        if p.manifest:
            manifest = p.manifest.read_text(encoding="utf-8")
            if not re.search(r"\bffi\s*:", manifest):
                raise FibrinError(
                    'add ffi: Ffi { symbols: ["fb_*"] } to the selected package.blood'
                )
            for path in self.layout.inputs:
                target = self.work / "package" / path.relative_to(p.root)
                target.parent.mkdir(parents=True, exist_ok=True)
                shutil.copyfile(path, target)
        else:
            manifest = (
                (RUNTIME / "package.blood")
                .read_text(encoding="utf-8")
                .replace(TOOLCHAIN, p.toolchain)
            )
            (self.package / "package.blood").write_text(manifest, encoding="utf-8")
        shutil.copytree(
            RUNTIME / "src",
            self.source / "fibrin_runtime",
            ignore=shutil.ignore_patterns("*_tests.blood", "*_spec.blood", "tests.blood"),
        )
        for original in p.sources:
            relative = original.relative_to(p.source) if p.source.is_dir() else Path(original.name)
            target = self.source / "user" / relative
            target.parent.mkdir(exist_ok=True, parents=True)
            text = original.read_text(encoding="utf-8")
            if not re.search(r"(?m)^\s*namespace\s+", text):
                text = f"namespace {p.namespace}\n" + text
            target.write_text(text, encoding="utf-8")

    def interface(self) -> Module:
        p = self.project
        base = self.work / "package" / self.layout.workspace
        user = (self.source / "user").relative_to(base).as_posix()
        # Build the typed index once. Without it each reflection query has to
        # recheck the entire staged package. Check the generated code separately.
        self.blood("check", quiet=True)
        outline = json.loads(
            self.blood(
                "--json",
                "map",
                p.namespace + ".*",
                "--outline",
                "--all",
                "--in",
                user,
                quiet=True,
            )
        )
        if not isinstance(outline, list):
            raise FibrinError("the Blood compiler truncated the public interface")
        externs = frozenset(
            entry["name"].removeprefix(p.namespace + ".")
            for entry in outline
            if entry["file"].startswith(user + "/")
            and entry["kind"] == "service"
            and "extern service " in entry.get("sig", "")
        )
        entries = {
            entry["name"]: entry
            for entry in outline
            if entry["kind"] in ("struct", "enum", "fn", "const")
            and (entry["sig"].startswith("pub ") or entry["kind"] in ("struct", "enum"))
            and entry["file"].startswith(user + "/")
            and entry["name"].startswith(p.namespace + ".")
            and entry["name"] != p.namespace + ".main"
        }
        # A name with a second component may be a method or a declaration
        # inside a subnamespace. Only the former belongs to this module.
        names = []
        for name, entry in entries.items():
            path = name.removeprefix(p.namespace + ".").split(".")
            if len(path) == 1:
                names.append(name)
            elif len(path) == 2 and entry["kind"] in ("fn", "const"):
                owner = entries.get(name.rsplit(".", 1)[0])
                if owner and owner["kind"] in ("struct", "enum"):
                    names.append(name)
        names.sort()
        items = []
        for batch in _symbol_batches(names):
            expected = set(batch)
            doc = json.loads(self.blood("--json", "show", "--sig", "--docs", *batch, quiet=True))
            for item in doc.get("items", [doc]):
                if item.get("name") not in expected:
                    raise FibrinError("could not reflect the requested Blood declaration")
                expected.remove(item["name"])
                entry = entries[item["name"]]
                item["kind"] = entry["kind"]
                item["private"] = not item["sig"].startswith("pub ")
                items.append(item)
            if expected:
                raise FibrinError(f"the Blood compiler omitted {min(expected)} from the interface")
        spec = Module(p.module, p.namespace, str(p.metadata.version), p.doc)
        return Interface(spec, p.explicit, host=p.manifest is not None, externs=externs).load(items)

    def generate(self) -> Module:
        if self._generated is not None:
            return self._generated
        self.stage()
        spec = self.interface()
        schema = self.work / "interface.json"
        schema.write_text(json.dumps(asdict(spec), ensure_ascii=False), encoding="utf-8")
        run(
            [str(generator(self.verbose)), str(schema), str(self.work)],
            cwd=self.work,
            verbose=self.verbose,
        )
        # Parsing alone accepts duplicate arguments. Compile without executing
        # the stub for check, stubgen and every wheel-building frontend.
        try:
            compile((self.work / "interface.pyi").read_bytes(), "interface.pyi", "exec")
        except SyntaxError as exc:
            raise FibrinError(f"invalid generated Python signature: {exc}") from exc
        shutil.copyfile(self.work / "bindings.blood", self.source / "fibrin_bindings.blood")
        self._generated = spec
        return spec

    def archive(self) -> None:
        self.blood(
            "build",
            "--emit",
            "staticlib",
            "--rt-prefix",
            "fibrin",
            "--emit-header",
            str(self.work / "fibrin_api.h"),
            "--release" if self.release else "--dev",
            "-o",
            str(self.work / "fibrin.a"),
        )

    def compile(self, target: Target) -> Artifact:
        p = self.project
        p.check_interpreter(target)
        flags = target.extension_flags(p.abi3, p.leaf, self.work, self.strip)
        if p.gil_used:
            flags.append("-DFIBRIN_GIL_USED=1")
        spec = self.generate()
        if not self._compiled:
            self.archive()
            self._compiled = True
        native = self.work / (p.leaf + target.suffix(p.abi3))
        link(self.work, target, native, flags, release=self.release, verbose=self.verbose)
        return Artifact(native, self.work / "interface.pyi", spec, target.tag(p.abi3))


@contextmanager
def build_dir(
    project: Project,
    *,
    verbose: bool = False,
    release: bool = True,
    strip: bool = False,
    offline: bool = False,
) -> Iterator[Build]:
    work = Path(tempfile.mkdtemp(dir=cache_dir(), prefix="work-"))
    try:
        yield Build(project, work, verbose, release, strip, offline)
    finally:
        if os.environ.get("FIBRIN_KEEP_BUILD") == "1":
            print(f"Fibrin kept build directory {work}", file=sys.stderr)
        else:
            shutil.rmtree(work)
