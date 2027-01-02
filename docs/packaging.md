# Build and distribute an extension

A consumer needs a compatible Python interpreter and a wheel for their platform. Blood and Clang are build tools. A normal wheel contains the extension, type stubs and Python distribution metadata. A mixed wheel also contains your Python package and its data files.

## Start with one module

```sh
fibrin new tally
cd tally
fibrin test
fibrin build --release --sdist
```

The project contains `src/lib.blood` and `pyproject.toml`. Add public functions to the generated namespace. Use `fibrin check` to check your Blood code and the bindings, `fibrin stubgen -o typings` to inspect the generated Python interface, and `fibrin develop` to install an editable build in a virtual environment. Rebuild after changing Blood code.

The build backend is `fibrin.backend`. The generated `[build-system]` table pins the Fibrin version or the exact Git commit used to create the project. With Fibrin already installed, `python -m pip install --no-build-isolation -e .` uses the local version.

`fibrin new` leaves the license of your project up to you. Set `project.license` and `project.license-files` in your own `pyproject.toml` when you choose one. The Fibrin runtime embedded in an extension is available under [MIT](../LICENSE-MIT) or [Apache-2.0](../LICENSE-APACHE).

## Add Blood to an existing Python project

Run these commands beside the project's `pyproject.toml`. For a package named
`soundkit`, the preview shows the new files, build requirements and import path.

```sh
fibrin init --dry-run
fibrin init
fibrin verify native --bindings
fibrin develop native
python -c 'from soundkit_native import add; print(add(19, 23))'
```

Fibrin creates a separate `native/` project named `soundkit-native`. Your
original build backend, dependencies and Python sources stay unchanged.
Install the companion in each development environment. To distribute it,
build its wheel separately and declare it as a dependency in the parent
package when ready.

Choose a different location with `--native-dir extensions/audio` or a
distribution name with `--name`. Fibrin refuses to reuse an existing
companion directory. In a directory without a `pyproject.toml`, `init`
creates the project in place. Both `init` and `new` accept `--dry-run`.

## Generate a GitHub Actions workflow

```sh
fibrin generate-ci native --stdout
fibrin generate-ci native
```

Omit `native` for a project in the current directory. The command writes
`.github/workflows/fibrin.yml` at the nearest Git root or at the project
root outside Git. Use `--out` for a different filename. Existing files
are protected. Fibrin selects a Python version that meets the project's
`requires-python` and stable ABI requirements. For example, `>=3.12.1,<3.13`
selects Python 3.12.1 or a later 3.12 patch. The workflow also respects
exact pins and excluded patches.

The workflow installs the pinned Blood toolchain, builds a Linux wheel in
isolation from an sdist, checks metadata and stable ABI use, imports the
wheel in a clean environment and runs `fibrin verify --release --bindings`.
It uploads nothing by default. Use `--no-bindings` for extensions that need
handwritten tests only. Review extra test packages, system libraries and
other platform requirements before committing. Isolated builds require
a resolvable Fibrin pin. During development you can supply your own wheel
directory via `PIP_FIND_LINKS`.

Only `--publish` adds a release job. It requests a portable Linux wheel,
checks the `v<project.version>` tag and sends the tested wheel and sdist
to PyPI using a separate trusted publishing job. Configure the `pypi`
environment and PyPI trusted publisher before pushing a release tag.

## Add a Python package

```sh
fibrin new tally-tools --mixed
cd tally-tools
fibrin develop
python -c 'from tally_tools import add; print(add(19, 23))'
```

The distribution name is `tally-tools`. Python imports `tally_tools`. Its `__init__.py` imports `add` from the native module `tally_tools._native`. This keeps the public Python API separate from the low-level functions.

```text
tally-tools/
    pyproject.toml
    src/lib.blood
    python/tally_tools/__init__.py
    tests/test_add.py
```

Fibrin includes files under `python/`. An existing `python/tally_tools/_native.pyi` or `python/tally_tools/py.typed` takes precedence over a generated file. Python changes to existing files are visible immediately after `develop`. Run `develop` again after adding files or rebuilding native code. The editable wheel points into `.fibrin/editable/` in the source tree. Distribute an ordinary wheel to other machines.

## Rebuild after edits

Run `fibrin develop --watch` in an activated virtual environment. Edit your Blood code, then open a fresh Python process when Fibrin says it is ready. A running process keeps its loaded extension. Press Ctrl+C to stop watching.

The watcher also picks up added and deleted sources, Python files, package metadata, workspace members and declared native inputs. A build error leaves the last successful native module in place. Fix the file and the watcher retries. It reruns the installer when the editable wheel's metadata or target path changes.

Development builds of `build`, `develop`, `test`, `check` and `stubgen` reuse Blood's project-specific compiler database. Each invocation stages a fresh source tree. With unchanged inputs, the wheel builder can reuse the native module and stubs. Edits that leave the generated C interface unchanged can reuse the compiled adapter. Custom native dependencies and external compiler flags disable final artifact reuse.

Use `--no-cache` for a clean rebuild, or `fibrin clean` to discard this project's development cache without removing installed modules or `dist/`. Set `FIBRIN_CACHE_DIR` to choose a private cache directory. Release builds, `verify`, `publish` and isolated PEP 517 builds always use fresh project storage.

## Choose interpreters and ABIs

```sh
fibrin build --release -i 3.11 -i 3.14 -i 3.14t
fibrin build --release --no-abi3 -i /path/to/python
fibrin build --release -i 3.14 --abi3-min 3.12
fibrin build --release -i 3.15 --abi3t
```

Pass `-i` once per installed interpreter. The first example needs two wheels. Both standard builds can use the same `cp311-abi3` extension. The free-threaded build gets a `cp314-cp314t` wheel. Fibrin compiles the Blood archive once and links each distinct target. This is a native build. All selected interpreters must run on the current machine and have headers installed.

| Option | `[tool.fibrin]` value | Wheel |
| --- | --- | --- |
| Default | omit `abi3` | `cp311-abi3` on standard Python, version-specific on free-threaded Python |
| `--no-abi3` | `abi3 = false` | Selected interpreter and build mode |
| `--abi3` | `abi3 = true` | Standard CPython 3.11+ |
| `--abi3-min 3.12` | `abi3 = "3.12"` | Standard CPython 3.12+, including the per-interpreter GIL slot |
| `--abi3t` | `abi3 = "3.15t"` | `cp315-abi3.abi3t` for standard and free-threaded CPython 3.15+ |

Minimum stable ABI versions from 3.11 through 3.15 are supported. The target headers must be at least as new as the minimum. The Python package's `requires-python` constraint also applies. A dual-ABI build uses CPython 3.15's module export slots and relative instance storage. See [Python stable ABI documentation](https://docs.python.org/3/c-api/stable.html).

## Windows x64

Windows extension builds are experimental. Use x64 CPython with development headers and import libraries, the [Blood 0.0.30 Windows distribution](https://github.com/anomalyco/blood/releases/tag/v0.0.30), LLVM (`clang.exe` and `lld-link.exe`), the Visual Studio C++ build tools and a Windows SDK. Place Blood and LLVM on `PATH`. Start in a Developer PowerShell for x64.

```powershell
python -m venv .venv
.\.venv\Scripts\Activate.ps1
python -m pip install 'git+https://github.com/Ameyanagi/fibrin.git'
fibrin new tally
fibrin doctor tally --probe
fibrin verify tally --bindings
fibrin build tally --release
```

Fibrin compiles the C adapter and Blood code into one `.pyd` with Blood's Windows shared-library linker. It generates the C declarations in a temporary build and compares them with the final exports. Only the final module goes into the wheel. Put native build options in `Ffi.windows` in your package manifest. Standalone embedding is available on Linux and macOS. If your account cannot create symbolic links, use `develop --watch` to refresh Python files after edits.

## Build Linux wheels for distribution

Install the optional repair tools in the environment running the CLI. Isolated Python builds install them automatically when you request a portable Linux policy.

```sh
python -m pip install 'auditwheel>=6.8' patchelf
fibrin build --release --compatibility manylinux
fibrin build --release --compatibility manylinux_2_34
```

The default `native` build uses a local platform tag. With `manylinux`, Fibrin asks [auditwheel](https://github.com/pypa/auditwheel) to inspect the ELF binaries, bundle eligible external dependencies and choose a compatible tag. An explicit policy requests a particular minimum libc version. If the binary uses symbols newer than the requested version, the build fails. Use a suitable older build environment for broader compatibility. Review the redistribution terms for any libraries included in a repaired wheel.

`pypi` selects automatic policy repair on Linux and keeps the native macOS deployment target on macOS. `linux` explicitly requests a local Linux wheel. The frontend also accepts `musllinux` policies for compatible systems. The tested Linux toolchains use glibc.

## Configure a project

Use standard static [Python project metadata](https://packaging.python.org/en/latest/specifications/pyproject-toml/) for the name, version, dependencies, entry points, readme and license files. Build options go under `[tool.fibrin]`.

```toml
[tool.fibrin]
module-name = "tally_tools._native"
namespace = "tally_tools"
source = "src"
python-source = "python"
toolchain = "0.0.30"
compatibility = "pypi"
include = ["tests", "docs/*.md"]
```

| Setting | Meaning |
| --- | --- |
| `module-name` | Importable native module name. Dots place the extension inside a package. |
| `namespace` | Blood namespace to scan for exported declarations. |
| `source` | A Blood file or directory. Defaults to `src`, or the selected package's source directory. |
| `python-source` | Directory of Python packages. Defaults to `python`. |
| `toolchain` | Blood version. Fibrin inherits the workspace or package pin when present. Conflicting pins are errors. |
| `test-runner` | Python test runner. Choose `auto`, `pytest` or `unittest`. |
| `manifest-path` | Select a `package.blood` containing FFI permission for `fb_*` symbols. |
| `native-inputs` | Extra project-relative file patterns to stage for native compilation and include in the source distribution. Requires `manifest-path`. |
| `doc` | Override the extension module docstring. |
| `explicit = true` | Export only declarations marked with `/// @py` or `/// @py(...)`. |
| `rich-errors = true` | Expose [scalar error fields and enum variants](errors.md#enable-rich-errors) and translate recognized standard failures. Defaults to `false`. |
| `gil-used = true` | Request the GIL if a native dependency relies on it. |
| `abi3` | Select a stable ABI minimum or an interpreter-specific build. |
| `compatibility` | Choose a native or audited portable platform tag. |
| `include` | Additional project-relative paths or glob patterns for the source distribution. |

Paths must stay within the project tree. The source package includes the project file, Blood and Python sources, selected manifest and lockfile, readme, license files and any selected extra inputs. Use `include` for tests, examples or documentation. The build never needs to write generated Blood bindings into your source directory.

## Use an existing Blood package

For extensions that need dependencies, host services or C code, select a Blood manifest. A project without one uses a minimal package with `caps: []` and only the `fb_*` FFI symbols.

```toml
[tool.fibrin]
namespace = "tally"
manifest-path = "native/package.blood"
```

This example grants the filesystem service to `native/package.blood`. Keep `fb_*` in the permitted symbols so the generated bindings can call the Python bridge.

```blood
Package {
    name: "tally"
    version: "0.1.0"
    toolchain: "0.0.30"
    caps: [.Fs]
    ffi: Ffi { symbols: ["fb_*"] }
}
```

An exported function in `native/src/lib.blood` can now read a file while detached from Python.

```blood
namespace tally

/// @py(nogil, error="OSError")
pub fn byte_count(path: str) -> u64 needs { std.sys.Fs } fails { std.sys.IoError, std.Malformed } {
    std.sys.Fs.read_text(path)?.len()
}
```

Fibrin supplies the requested services from `std.sys.Host`. Blood checks the package's capabilities. Functions may also use `py.Python` when they stay attached, or an `extern service` declared locally or by a dependency. List the native symbols and C sources in the declaring package's `ffi`. Fibrin stages package-relative `c_sources`, adjacent `.h` files and headers (`.h` and `.inc`) in relative `include_dirs`.

For example, if a dependency named `renderer` exposes `pub extern service Host`, give that dependency `allow_ffi: true` and name `renderer.Host` in your wrapper's `needs` clause. Fibrin checks the service declaration in the compiler index and supplies it at the generated entry point. A wrapper can combine this with `std.sys.Fs` when saving a frame to disk. The manifest must also grant the capabilities required by the dependency.

Use `native-inputs = ["native/shaders/**/*.inc", "native/window/detail.c"]` when a C file embeds data or includes an implementation file that sits outside the declared header directories. Fibrin copies each match to the same relative path in the build workspace. Each pattern must match at least one file and exclude `.blood` sources. Only `c_sources` selects translation units to compile, so including `detail.c` this way avoids duplicate definitions. Use `include` for files that only need to ship in the source archive.

On Linux, compile native C dependencies with `-fPIC` in the appropriate `c_flags`. When the executable relies on optional libraries supplied by its linker, declare required extension libraries explicitly in `libs`. Test the wheel by importing it outside the source tree so the dynamic loader can detect missing symbols.

For example, a C source file using zlib can declare `common: Link { c_sources: ["native/codec.c"], libs: ["z"] }` inside `Ffi`. Blood compiles the C source into its archive. Fibrin passes the selected workspace packages' required libraries, search directories, platform frameworks and native linker flags to the final link. Declare platform-specific dependencies in `linux` or `macos`. Provide system libraries on the build host. For a package-local `libs: ["codec"]` and `lib_dirs: ["vendor"]`, the source distribution includes `vendor/libcodec.a` if present. Prebuilt archives must match the target platform and be suitable for linking into a shared object.

For a workspace, put `pyproject.toml` at or above `workspace.blood` and point `manifest-path` at the member to export. Keep the toolchain selection and `package.lock` at the workspace root. The build and source distribution preserve member paths, including sibling `.Path` dependencies and `members` patterns such as `"libs/*"`. Fibrin uses the selected package's `src` setting, then a `src/` subdirectory if present, then its own directory. Set `source` explicitly to limit the exported package to a file or subtree. The [workspace test](../tests/test_manifest.py) builds a wheel from an unpacked source archive and calls Blood, C and filesystem functions.

## Check the toolchain

Run `fibrin doctor [path]` to see the project’s Python ABI, wheel tag before any platform repair, and the source of the Blood pin. Add `--probe` to build offline and import the result or `--json` for a structured report. If your shell selects a different Blood version, unset `BLOOD_TOOLCHAIN`. Install the project version with `blood toolchain install 0.0.30` on Linux or macOS.

New projects pin Fibrin to its exact release version. An installation from the Fibrin Git repository uses the recorded commit instead. When developing against a local checkout, install that checkout in the build environment and use `--no-build-isolation` for pip builds.

## Reproducibility and release checks

Set `SOURCE_DATE_EPOCH` to a nonnegative Unix timestamp to control archive timestamps. Without it, Fibrin uses the earliest representable timestamps in the archive formats. Pin dependencies and the compiler for reproducibility. Set `BLOOD_JOBS` to control compiler parallelism. Use `--offline` to disable Blood dependency downloads. Python's build frontend controls its own dependency installation.

```sh
python -m pip wheel . -w dist -Ccompatibility=manylinux -Cstrip=true
python -m pip install -e . -Crelease=false
python -m pip install twine abi3audit
fibrin publish --dry-run
```

The backend accepts boolean `release`, `strip`, `offline` and `verbose` settings, as well as `abi3` and `compatibility`. Editable installs use the native platform. On Linux, publishing defaults to automatic portability repair. For a private index that accepts native Linux wheels, pass `--compatibility native` explicitly.

Use `fibrin build --validate` to check the exact wheel after any platform repair. Fibrin verifies archive paths and duplicates, the SHA-256 hashes and sizes in `RECORD`, distribution metadata, platform and ABI tags, the extension and its stub. It runs `abi3audit --strict` on stable wheels. Install `abi3audit` or Fibrin's `release` extra in the build environment.

On Linux and macOS, Fibrin uses `nm` or `llvm-nm` to check that the extension exports only the Python initializer. On macOS, `otool` checks the deployment target and, for `pypi`, rejects absolute dependencies outside system library locations. Windows shared libraries include native Blood exports. When `llvm-readobj` is available, Fibrin also checks the initializer in their export table.

For every selected interpreter, Fibrin compiles the stub and imports the unpacked extension outside the checkout. Install the extension's runtime dependencies in those interpreters first. A failed check leaves existing output wheels intact.

`fibrin publish --dry-run` includes those checks, builds the source distribution and runs Twine's strict checks when available. It uploads nothing. The command `fibrin publish` without `--dry-run` performs a real upload with Twine or uv.

## Release Fibrin itself

The [release workflow](../.github/workflows/release.yml) accepts version tags that exactly match the Python package version, such as `v0.2.0a1`. Keep the version in `pyproject.toml`, the package, examples and test projects in sync. Configure the `pypi` GitHub environment and [PyPI trusted publisher](https://docs.pypi.org/trusted-publishers/using-a-publisher/) for the repository, workflow `release.yml` and environment `pypi` before tagging.

After CI passes, the workflow builds the Fibrin wheel from its source archive. It installs that wheel outside the checkout and uses it to create, verify, build and import a new extension. The only files published are the Fibrin source archive and the Python build tool wheel. The sample extension stays in the test job.
