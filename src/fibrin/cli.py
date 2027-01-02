"""The fibrin command line. Build operations share the PEP 517 implementation."""

from __future__ import annotations

import argparse
import json
import os
import shutil
import subprocess
import sys
import tempfile
import zipfile
from dataclasses import replace
from pathlib import Path

from . import __version__
from .compiler import Build, build_dir
from .distribution import atomic_output, sdist, source_files, wheel, wheel_from_build, wheels
from .doctor import doctor
from .embedding import embed, script_project
from .errors import FibrinError
from .project import Project, cache_dir
from .scaffold import plan as scaffold
from .testing import test_wheel
from .toolchain import Target, run


def _common(p: argparse.ArgumentParser, *, multiple: bool = False) -> None:
    p.add_argument("-r", "--release", action="store_true", help="optimize the native build")
    p.add_argument("-v", "--verbose", action="store_true", help="print the tool invocations")
    p.add_argument("--offline", action="store_true", help="disable Blood dependency downloads")
    p.add_argument(
        "-i",
        "--interpreter",
        action="append" if multiple else "store",
        metavar="PYTHON",
        help="Python executable or version" + (" (repeatable)" if multiple else ""),
    )


def parser() -> argparse.ArgumentParser:
    root = argparse.ArgumentParser(
        prog="fibrin", description="Build Python extensions and applications in Blood."
    )
    root.add_argument("-V", "--version", action="version", version=f"fibrin {__version__}")
    commands = root.add_subparsers(dest="cmd", title="commands", required=True)
    clean = commands.add_parser("clean", help="clear this project's development build cache")
    clean.add_argument("path", type=Path, nargs="?", default=Path.cwd())
    inspect = commands.add_parser(
        "inspect", help="show the Python API, verification plan and copy costs"
    )
    inspect.add_argument("path", type=Path, nargs="?", default=Path.cwd())
    api = commands.add_parser("api", help="check compatibility with an earlier Python API")
    diff = api.add_subparsers(dest="action", required=True).add_parser(
        "diff", help="compare API snapshots"
    )
    diff.add_argument("baseline", type=Path, help="JSON from fibrin inspect --json")
    diff.add_argument(
        "path", type=Path, nargs="?", default=Path.cwd(), help="project or second JSON snapshot"
    )
    diff.add_argument(
        "--fail-on-new-skips",
        action="store_true",
        help="also fail when a binding newly skips verification",
    )
    for p in (inspect, diff):
        p.add_argument("--json", action="store_true", help="write machine-readable JSON")
        p.add_argument("--offline", action="store_true", help="disable Blood dependency downloads")
    for cmd, help_ in (("new", "create a project"), ("init", "initialize an existing directory")):
        p = commands.add_parser(cmd, help=help_)
        if cmd == "init":
            p.add_argument("path", type=Path, nargs="?", default=Path.cwd())
            p.add_argument(
                "--native-dir",
                type=Path,
                help="companion directory in a Python project (default: native)",
            )
        else:
            p.add_argument("path", type=Path)
        p.add_argument(
            "--dry-run",
            action="store_true",
            help="show files, metadata and import path without writing",
        )
        p.add_argument("--name", help="distribution name (defaults to the directory name)")
        p.add_argument(
            "--mixed", action="store_true", help="include a Python package around the native module"
        )

    ci = commands.add_parser(
        "generate-ci", help="generate a GitHub Actions workflow for an extension"
    )
    ci.add_argument("path", type=Path, nargs="?", default=Path.cwd())
    location = ci.add_mutually_exclusive_group()
    location.add_argument("-o", "--out", type=Path, help="write a new workflow file")
    location.add_argument("--stdout", action="store_true", help="preview the workflow")
    ci.add_argument(
        "--publish", action="store_true", help="include an opt-in tagged release to PyPI"
    )
    ci.add_argument("--no-bindings", action="store_true", help="use explicit suites only")

    for cmd, help_ in (
        ("build", "build a wheel"),
        ("develop", "build and install into a virtual environment"),
        ("check", "type-check generated and handwritten Blood"),
        ("stubgen", "write a Python type stub"),
        ("sdist", "build a source distribution"),
        ("test", "run Python tests against a freshly built wheel"),
        ("verify", "check bindings, run Blood tests and test the built wheel"),
        ("publish", "build a release wheel and source archive, then upload them"),
    ):
        p = commands.add_parser(cmd, help=help_)
        p.add_argument(
            "path",
            nargs="?",
            default=Path.cwd(),
            type=Path,
            help="project directory or pyproject.toml",
        )
        if cmd != "sdist":
            _common(p, multiple=cmd in ("build", "publish"))
            abi = p.add_mutually_exclusive_group()
            abi.add_argument(
                "--abi3",
                action=argparse.BooleanOptionalAction,
                default=None,
                help="override stable-ABI selection",
            )
            abi.add_argument(
                "--abi3t",
                action="store_const",
                dest="abi3",
                const="3.15t",
                help="build one stable wheel for standard and free-threaded CPython 3.15+",
            )
            abi.add_argument(
                "--abi3-min",
                choices=("3.11", "3.12", "3.13", "3.14", "3.15"),
                dest="abi3",
                help="choose the stable ABI minimum on standard CPython",
            )
            p.add_argument("--strip", action="store_true", help="strip local symbols")
        if cmd in ("build", "publish"):
            p.add_argument(
                "--compatibility",
                "--compat",
                metavar="POLICY",
                help="native, pypi, manylinux, musllinux or an explicit policy such as manylinux_2_34",
            )
        if cmd in ("build", "publish", "sdist", "stubgen"):
            p.add_argument("-o", "--out", type=Path, help="output directory (default: dist)")
        if cmd == "build":
            p.add_argument("--sdist", action="store_true", help="also build the source archive")
            p.add_argument(
                "--validate",
                action="store_true",
                help="check wheel contents, ABI and imports before writing output",
            )
        if cmd in ("build", "check", "stubgen", "test", "develop"):
            p.add_argument("--no-cache", action="store_true", help="use a fresh development build")
        if cmd == "develop":
            p.add_argument("--watch", action="store_true", help="rebuild after source changes")
            p.add_argument("--no-deps", action="store_true", help="do not install dependencies")
        if cmd in ("test", "verify"):
            p.add_argument("--runner", choices=("auto", "pytest", "unittest"), default="auto")
        if cmd == "verify":
            p.add_argument(
                "--bindings",
                action="store_true",
                help="compare service-free functions with direct Blood calls",
            )
            p.add_argument(
                "--binding",
                dest="bindings_named",
                action="append",
                default=[],
                metavar="NAME",
                help="verify this Python function or class (repeatable)",
            )
            p.add_argument(
                "--fail-on-new-skips",
                type=Path,
                metavar="BASELINE.json",
                help="check all binding eligibility against an API snapshot",
            )
            p.add_argument("--blood-only", action="store_true", help="skip wheel and Python tests")
            p.add_argument("--engine", choices=("auto", "native", "vm", "both"), default="auto")
            p.add_argument(
                "-k",
                dest="filters",
                metavar="TEXT",
                action="append",
                default=[],
                help="select Blood tests (repeatable)",
            )
            select = p.add_mutually_exclusive_group()
            select.add_argument(
                "--seed", metavar="N", type=int, help="seed Blood tests or generated binding cases"
            )
            select.add_argument("--seeds", metavar="[START:]COUNT", help="sweep Blood seeds")
            p.add_argument(
                "--trials", metavar="N", type=int, help="set trials per binding or Blood test"
            )
            select.add_argument(
                "--replay",
                metavar="TOKEN",
                help="replay a Blood test, binding token or saved .json case",
            )
            p.add_argument(
                "--save-failure",
                metavar="FILE.json",
                help="save a minimized binding mismatch as data relative to the project",
            )
            select.add_argument("--fuzz", metavar="N", help="search for N cases or Ns seconds")
        if cmd == "publish":
            p.add_argument(
                "--dry-run", action="store_true", help="build and validate without uploading"
            )
            p.add_argument("--repository-url", help="custom Python package upload URL")

    for cmd, help_ in (
        ("embed", "build an executable that embeds Python"),
        ("run", "run a Blood file or project with embedded Python"),
    ):
        p = commands.add_parser(cmd, help=help_)
        _common(p)
        p.add_argument(
            "script",
            type=Path,
            metavar="PATH",
            nargs="?",
            default=Path("."),
            help="Blood file or Fibrin project (default: current directory)",
        )
        p.add_argument("--entry", default="run", help="Blood entry function (default: run)")
        if cmd == "embed":
            p.add_argument("-o", "--out", type=Path, help="executable path")
    doctor = commands.add_parser("doctor", help="check the Python and native toolchains")
    doctor.add_argument("path", nargs="?", type=Path, help="Fibrin project or pyproject.toml")
    doctor.add_argument("-i", "--interpreter", metavar="PYTHON")
    doctor.add_argument("--json", action="store_true", help="emit a machine-readable report")
    doctor.add_argument(
        "--probe", action="store_true", help="build and import this project offline"
    )
    return root


def _target(opts: argparse.Namespace) -> Target:
    interpreter = opts.interpreter
    if isinstance(interpreter, list):
        interpreter = interpreter[0]
    if not interpreter and os.environ.get("VIRTUAL_ENV"):
        executable = "Scripts/python.exe" if sys.platform == "win32" else "bin/python"
        interpreter = str(Path(os.environ["VIRTUAL_ENV"]) / executable)
    return Target.detect(interpreter)


def _install(target: Target, project: Project, archive: Path, no_deps: bool) -> int:
    uv = shutil.which("uv")
    if uv:
        cmd = [
            uv,
            "pip",
            "install",
            "--python",
            target.executable,
            "--reinstall-package",
            project.metadata.name,
        ]
    else:
        cmd = [target.executable, "-m", "pip", "install", "--force-reinstall"]
    if no_deps:
        cmd.append("--no-deps")
    return subprocess.call([*cmd, str(archive)])


def _develop(target: Target, opts: argparse.Namespace, options: dict[str, bool]) -> int:
    from .development import watch

    if not target.venv:
        raise FibrinError("activate a virtual environment or use -i /path/to/venv/bin/python")
    installed: bytes | None = None

    def rebuild(project: Project) -> int:
        nonlocal installed
        if opts.abi3 is not None:
            project = replace(project, abi3=opts.abi3)
        # An editable wheel contains just metadata and the shadow directory's
        # .pth file. Its RECORD changes precisely when it needs reinstalling.
        record: bytes | None = None

        def install(path: Path) -> None:
            nonlocal record
            with zipfile.ZipFile(path) as z:
                record = z.read(project.dist_info + "/RECORD")
            if record != installed and _install(target, project, path, opts.no_deps):
                raise FibrinError(f"could not install {project.metadata.name}")

        with build_dir(project, **options) as build:
            wheel_from_build(build, target, build.work / "dist", editable=True, install=install)
        installed = record
        return 0

    if opts.watch:
        watch(opts.path, rebuild)
        return 0
    return rebuild(Project.load(opts.path))


def _verify(build: Build, target: Target, opts: argparse.Namespace, extra: list[str]) -> int:
    if opts.blood_only and (extra or opts.runner != "auto"):
        raise FibrinError("--blood-only cannot be combined with Python test options")
    if opts.fail_on_new_skips:
        if opts.replay or opts.bindings_named:
            selection_flag = "--replay" if opts.replay else "--binding"
            raise FibrinError(
                f"--fail-on-new-skips requires the full verification plan. Remove {selection_flag}"
            )
        opts.bindings = True
    if opts.trials is not None and (
        opts.replay
        or opts.fuzz
        or opts.seeds
        or (opts.seed is not None and not (opts.bindings or opts.bindings_named))
    ):
        raise FibrinError("use --trials and --seed together only for --bindings")
    if opts.replay and opts.filters:
        raise FibrinError("--replay identifies one Blood test. Remove -k to replay it")
    from .verification import cases

    replay = (
        opts.replay
        if opts.replay and (opts.replay.startswith(cases.PREFIXES) or opts.replay.endswith(".json"))
        else None
    )
    bindings = bool(opts.bindings or opts.bindings_named or replay)
    if opts.save_failure and (not bindings or replay):
        raise FibrinError("use --save-failure with --bindings or --binding NAME")
    if bindings and (opts.blood_only or opts.fuzz or opts.seeds or (opts.replay and not replay)):
        raise FibrinError("use --bindings with --seed, --trials or a Fibrin replay token")
    if replay and (opts.bindings_named or extra or opts.runner != "auto"):
        raise FibrinError("a Fibrin replay selects one binding and does not run Python tests")
    spec = build.generate()
    build.blood("check")
    if opts.fail_on_new_skips:
        from .api_diff import check_coverage
        from .contracts import contract

        check_coverage(opts.fail_on_new_skips, contract(build, spec))
    print(f"Checked {spec.name} ({len(spec.functions)} bindings)", flush=True)
    selection = [arg for text in opts.filters for arg in ("-k", text)]
    for option in ("seed", "seeds", "trials", "replay", "fuzz"):
        if bindings and option in ("seed", "trials", "replay"):
            continue
        value = getattr(opts, option)
        if value is not None:
            selection.extend([f"--{option}", str(value)])
    if not replay and (opts.blood_only or selection or opts.engine != "auto" or build.has_tests()):
        engines = ("native", "vm") if opts.engine == "both" else (opts.engine,)
        for engine in engines:
            args = [] if engine == "auto" else ["--engine", engine]
            if build.release and engine != "vm" and not (opts.fuzz or opts.replay):
                args.append("--release")
            result = build.blood("test", *args, *selection, quiet=True)
            print(f"Blood ({engine}) {result.strip()}", flush=True)
    elif not replay:
        print("No Blood tests found", flush=True)
    if opts.blood_only:
        return 0
    path = wheel_from_build(build, target, build.work / "dist")
    if bindings:
        from .verification import verify_bindings

        verify_bindings(
            build,
            spec,
            path,
            target,
            opts.bindings_named,
            opts.seed or 0,
            opts.trials if opts.trials is not None else 24,
            replay,
            opts.save_failure,
            fail_on_new_skips=bool(opts.fail_on_new_skips),
        )
        if replay:
            return 0
    return test_wheel(
        build.project, target, path, opts.runner, extra, allow_smoke=True, checked_bindings=bindings
    )


def _publish(opts: argparse.Namespace, artifacts: list[Path]) -> int:
    paths = [str(path) for path in artifacts]
    if twine := shutil.which("twine"):
        run([twine, "check", "--strict", *paths], verbose=opts.verbose)
    if opts.dry_run:
        print("Dry run complete. No files uploaded.")
        return 0
    if twine:
        args = [twine, "upload"]
        if opts.repository_url:
            args += ["--repository-url", opts.repository_url]
    elif uv := shutil.which("uv"):
        args = [uv, "publish"]
        if opts.repository_url:
            args += ["--publish-url", opts.repository_url]
    else:
        raise FibrinError("install twine or uv to upload packages")
    return subprocess.call([*args, *paths])


def dispatch(opts: argparse.Namespace, extra: list[str]) -> int:
    cmd = opts.cmd
    if cmd in ("inspect", "api"):
        from . import api_diff, contracts

        if cmd == "inspect":
            data = contracts.inspect_project(opts.path, opts.offline)
            print(
                json.dumps(data, sort_keys=True, indent=2) if opts.json else contracts.render(data)
            )
            return 0
        old = api_diff.read(opts.baseline)
        current = (
            api_diff.read(opts.path)
            if opts.path.is_file() and opts.path.suffix == ".json"
            else contracts.inspect_project(opts.path, opts.offline)
        )
        report = api_diff.compare(old, current, fail_on_new_skips=opts.fail_on_new_skips)
        print(json.dumps(report, indent=2) if opts.json else api_diff.render(report))
        return 0 if report["ok"] else 1
    if cmd in ("new", "init"):
        layout = scaffold(
            opts.path,
            name=opts.name,
            mixed=opts.mixed,
            init=cmd == "init",
            native_dir=getattr(opts, "native_dir", None),
        )
        if opts.dry_run:
            print(f"Would create {layout.path} (import {layout.module})")
            for name in layout.files:
                print(f"  {name}")
            print(layout.files["pyproject.toml"], end="")
        else:
            dest = layout.write()
            print(f"Created {dest}\nRun 'fibrin verify --bindings' inside this directory.")
            print(f"Then run 'fibrin develop' and import {layout.module}.")
        return 0
    if cmd == "generate-ci":
        from .ci import generate_ci

        print(
            generate_ci(
                Project.load(opts.path), opts.out, opts.stdout, opts.publish, not opts.no_bindings
            ),
            end="",
        )
        return 0
    if cmd == "sdist":
        project = Project.load(opts.path)
        print(sdist(project, opts.out or project.root / "dist"))
        return 0
    if cmd == "clean":
        from .development import clean

        project = Project.load(opts.path)
        clean(project)
        print(f"Cleared the development build cache for {project.root}")
        return 0
    target = _target(opts)
    if cmd == "doctor":
        return doctor(target, opts.path, machine=opts.json, probe=opts.probe)

    build_opts = dict(
        verbose=opts.verbose,
        release=opts.release or cmd == "publish",
        strip=getattr(opts, "strip", False),
        offline=opts.offline,
        incremental=not getattr(opts, "no_cache", True),
    )
    if cmd in ("embed", "run"):
        standalone = not opts.script.is_dir() and opts.script.name != "pyproject.toml"
        project = script_project(opts.script) if standalone else Project.load(opts.script)
        with build_dir(project, **build_opts) as build:
            if cmd == "run":
                exe = build.work / "program"
                embed(build, target, exe, opts.entry)
                return subprocess.call([str(exe), *extra])
            path = opts.out or (
                opts.script.with_suffix("") if standalone else project.root / "dist" / project.leaf
            )
            if path.exists():
                inputs = [project.source] if standalone else source_files(project)
                if any(p.is_file() and path.samefile(p) for p in inputs):
                    raise FibrinError("program output cannot replace a project input")
            with atomic_output(path) as temp:
                embed(build, target, temp, opts.entry)
            print(path)
            return 0

    if cmd == "develop":
        return _develop(target, opts, build_opts)
    project = Project.load(opts.path)
    if opts.abi3 is not None:
        project = replace(project, abi3=opts.abi3)
    dest = getattr(opts, "out", None) or project.root / "dist"
    if cmd == "verify":
        with build_dir(project, **build_opts) as build:
            return _verify(build, target, opts, extra)
    if cmd in ("check", "stubgen"):
        with build_dir(project, **build_opts) as build:
            spec = build.generate()
            stubs = build.work / "interface.pyi"
            build.blood("check")
            if cmd == "check":
                print(f"Checked {spec.name} ({len(spec.functions)} bindings)")
            else:
                path = dest / project.module_path.with_suffix(".pyi")
                with atomic_output(path) as temp:
                    shutil.copyfile(stubs, temp)
                print(path)
        return 0
    if cmd == "test":
        with tempfile.TemporaryDirectory(dir=cache_dir(), prefix="dev-") as tmp:
            path = wheel(project, target, Path(tmp), **build_opts)
            return test_wheel(project, target, path, opts.runner, extra)
    if opts.compatibility is not None:
        project = replace(project, compatibility=opts.compatibility)
    elif cmd == "publish" and project.compatibility == "native":
        project = replace(project, compatibility="pypi")
    targets = [target, *(Target.detect(exe) for exe in (opts.interpreter or [])[1:])]
    artifacts = wheels(
        project, targets, dest, validate=cmd == "publish" or opts.validate, **build_opts
    )
    if cmd == "publish" or opts.sdist:
        artifacts.append(sdist(project, dest))
    for artifact in artifacts:
        print(artifact, flush=True)
    if cmd == "publish":
        return _publish(opts, artifacts)
    return 0


def main(args: list[str] | None = None) -> int:
    args = list(sys.argv[1:] if args is None else args)
    extra = []
    if args and args[0] in ("test", "verify", "run") and "--" in args:
        i = args.index("--")
        args, extra = args[:i], args[i + 1 :]
    opts = parser().parse_args(args)
    try:
        return dispatch(opts, extra)
    except (FibrinError, OSError) as exc:
        if getattr(opts, "json", False):
            print(json.dumps({"ok": False, "error": str(exc)}))
        else:
            print(f"fibrin: {exc}", file=sys.stderr)
        return 1
    except KeyboardInterrupt:
        return 130
