# Developer Guide

## Directory Structure

```text
pto-runtime/
├── src/
│   ├── common/task_interface/            # Cross-architecture shared headers (data_type.h, tensor.h, task_args.h)
│   └── {arch}/                         # Architecture-specific code (a2a3, a5)
│       ├── platform/                   # Platform-specific implementations
│       │   ├── include/                # Shared headers (host/, aicpu/, aicore/, common/)
│       │   ├── shared/                 # Sources shared between onboard and sim backends (compiled into both)
│       │   ├── onboard/               # Real hardware backend
│       │   │   ├── host/              # Host runtime (.so)
│       │   │   ├── aicpu/             # AICPU kernel (.so)
│       │   │   └── aicore/            # AICore kernel (.o)
│       │   └── sim/                   # Thread-based simulation backend
│       │       ├── host/
│       │       ├── aicpu/
│       │       └── aicore/
│       │
│       └── runtime/                   # Runtime implementations
│           ├── common/                # Shared components across runtimes
│           ├── host_build_graph/      # Host-built graph runtime
│           └── tensormap_and_ringbuffer/  # Advanced production runtime
│
├── python/                            # Language bindings
│   ├── bindings/                      # nanobind extension module (_task_interface)
│   │   ├── CMakeLists.txt
│   │   ├── task_interface.cpp
│   │   └── worker_bind.h
│   └── simpler/                       # Stable user-facing API (packaged in wheel)
│       ├── worker.py                  # Unified Worker (L2 single-chip, L3 distributed)
│       ├── task_interface.py          # Python re-exports of nanobind types + helpers
│       ├── env_manager.py             # Environment variable management
│       ├── kernel_compiler.py         # Transitional, ships in wheel; use simpler_setup version
│       ├── runtime_compiler.py        # Transitional, ships in wheel; use simpler_setup version
│       ├── elf_parser.py              # Transitional, ships in wheel; use simpler_setup version
│       └── toolchain.py               # Transitional, ships in wheel; use simpler_setup version
│
├── simpler_setup/                     # Test framework + authoritative compilers (packaged in wheel)
│   ├── scene_test.py                  # SceneTestCase + @scene_test decorator
│   ├── runtime_builder.py             # RuntimeBuilder (pre-built lookup or compile)
│   ├── runtime_compiler.py            # Authoritative copy of runtime cmake driver
│   ├── kernel_compiler.py             # Authoritative copy of kernel compiler
│   ├── toolchain.py                   # Authoritative copy
│   ├── elf_parser.py                  # Authoritative copy
│   ├── platform_info.py               # Platform/runtime discovery
│   ├── environment.py                 # PROJECT_ROOT resolver (wheel vs source tree)
│   ├── pto_isa.py                     # pinned PTO-ISA checkout management
│   ├── build_runtimes.py              # Pre-build all runtime variants (invoked by pip install)
│   └── _assets/                       # (wheel only) src/ + build/lib/ shipped with wheel
│
├── examples/                          # Working examples
│   └── {arch}/                        # Architecture-specific examples
│       ├── host_build_graph/
│       └── tensormap_and_ringbuffer/
│
├── tests/                             # Test suite
│   ├── ut/                           # Unit tests
│   │   ├── py/                       # Python unit tests (pytest)
│   │   └── cpp/                      # C++ unit tests (GoogleTest)
│   └── st/                           # Device scene tests (hardware-only)
│
└── docs/                              # Documentation
```

## Role-Based Directory Ownership

| Role | Directory | Responsibility |
| ---- | --------- | -------------- |
| **Platform Developer** | `src/{arch}/platform/` | Platform-specific logic and abstractions |
| **Runtime Developer** | `src/{arch}/runtime/` | Runtime logic (host, aicpu, aicore, common) |
| **Codegen Developer** | `examples/` | Code generation examples and kernel implementations |

**Rules:**

- Stay within your assigned directory unless explicitly requested otherwise
- Create new subdirectories under your assigned directory as needed
- When in doubt, ask before making changes to other areas

## Compilation Pipeline

The build has two layers: **runtime binaries** (platform-dependent, user-code-independent) and **user code** (orchestration + kernels, compiled per-example).

### Runtime binaries

Runtime binaries (host `.so`, aicpu `.so`, aicore `.o`) are pre-built during `pip install .` and cached in `build/lib/{arch}/{variant}/{runtime}/`. After wheel install they are shipped under `simpler_setup/_assets/build/lib/...`; `simpler_setup/environment.py::PROJECT_ROOT` resolves the right location automatically (see [Path resolution](#path-resolution)). The pipeline:

1. `simpler_setup/build_runtimes.py` — detects available toolchains, iterates all (platform, runtime) combinations
2. `simpler_setup/runtime_builder.py` — orchestrates per-runtime build (lookup pre-built or compile)
3. `simpler_setup/runtime_compiler.py` — invokes cmake for each target (host, aicpu, aicore)

For `host_build_graph` on A5 (hardware and simulation) and A6 (hardware),
deploy and roll back the host, AICPU and AICore binaries together with
`calendar.sha256`.
The three binaries must agree on the register table size and the Calendar
EXIT release word. A mixed pair can acknowledge EXIT while the worker
continues waiting for a different release value.

`RuntimeBuilder` serializes concurrent builds targeting the same `(arch, variant,
runtime)` output directory (even when callers use separate cache directories)
through manifest publication while compiling targets in parallel within a build,
records the three checksums after a successful build, and checks them when
looking up prebuilt binaries. On A5, `ChipWorker::init` also verifies
the loaded host runtime's Calendar contract version
(`simpler_a5_calendar_host_contract_version`) before launch. A5 contract v2
requires a 256-byte launch descriptor. Because `dlopen`
reuses an already-loaded `libhost_runtime.so` mapped from the same path, unload
older runtime modules or restart the process (or deploy to a separate versioned
directory) when upgrading or rolling back in place. If a build was interrupted
or the manifest is missing, rebuild or reinstall the complete runtime. Keep
the directory unchanged between lookup and worker initialization. Callers
supplying their own binary paths must provide a matched set.

Persistent cmake build directories under `build/cache/` enable incremental compilation — only changed files are recompiled.

Runtime cache validity follows source contents and the pinned PTO-ISA version,
not Git history. Documentation-only commits and unchanged exported snapshots
preserve the cache. Normal source edits retain CMake incrementality; depfiles
select the objects to rebuild. Backdated or removed inputs, replacements of the
compiler/linker executables, pin changes, and missing or malformed input
provenance trigger a conservative clean rebuild. Source-file content checks
also detect edits that preserve modification times. This does not provide
cross-worktree object reuse.

**Architecture note:** binaries are built separately for each architecture and
backend. The onboard AICore targets are `dav-c220-cube/vec` for a2a3 and
`dav-c310-cube/vec` for a5, so their artifacts are not interchangeable.
`pip install .` selects architectures from the available toolchains. A5 additionally
requires the HCCL channel-config API used by the pinned URMA provider (including
`HcclChannelAcquireWithConfig`). If A5 is selected and these declarations are
absent, the build fails with an SDK requirement error; it does not silently omit
A5 or delete existing artifacts. Set `ASCEND_HOME_PATH` to a compatible SDK.
For an intentionally A2/A3-only install, use
`pip install --no-build-isolation . --config-settings=build.targets=build_package_a2a3`;
use `build_package_sim` for simulation only. Build availability does not imply
that the host has both kinds of NPU.
Toolchain detection (`build_runtimes.py`):

- **sim** (a2a3sim, a5sim, wsesim): requires `gcc` + `g++` in `PATH`
- **onboard** (a2a3, a5): requires `ccec` in `PATH` + cross-compiler under `ASCEND_HOME_PATH`

Platform documentation: [A2/A3](../src/a2a3/docs/platform.md),
[A5](../src/a5/docs/platform.md), [WSE](../src/wse/docs/README.md).

### User code (per-example)

1. `simpler_setup/kernel_compiler.py` — compiles user-written kernel `.cpp` files (one per `func_id`)
2. `python/bindings/` — nanobind extension providing ChipWorker, task types, and distributed types to Python

### Host Build Graph orchestration ABI

Rebuild the runtime and all orchestration shared libraries together on A2/A3,
A5, A6 and WSE, including libraries that submit no resource edges. Use
`KernelCompiler.compile_orchestration("host_build_graph", ...)` from the
matching installation and replace cached orchestration binaries. Roll back
both sides together.

At registration the A2/A3, A5 and A6 hosts call the library's `framework_check_orch_abi` with
ABI version 3, `sizeof(OrchOps)` and the runtime's capability mask. A missing
symbol, a version or size mismatch, or an unknown bit fails registration.
Reordering fields without changing the table size requires a version bump
because the check cannot detect the change.

Deploy the WSE Runtime, orchestration libraries, PE Executor and kernels
together from one build. WSE resolves the orchestration entry, context binding
and cleanup symbols at registration. Replace cached binaries whenever the
interface changes. WSE performs no runtime ABI version negotiation.

Direct callers of `simpler_prepare_run` and `simpler_run` must pass the
target runtime's fixed argument layout. For WSE, construct `wse::ChipArgs`
from `wse/chip_arg_limits.h`, check `sizeof(args) == get_chip_args_size()`
and set `descriptor.chip_args_size = sizeof(args)`. A WSE run needs this
layout even for an empty signature or a 384-slot callable. The other
platforms use `ChipStorageTaskArgs`. Keep the snapshot alive through
finalization, including retries.

`ChipCallable` wire version 4 uses the same fixed header on every platform.
The header records both the reserved capacity and the number of declared
arguments. The builder selects the capacity when it creates the image.

```text
[fixed header][signature capacity x ArgDirection][orch SO][aligned children][optional CCU package]
              ^ storage_                         ^ binary_data()
```

The signature reserves the sum of the platform's Tensor and Scalar limits.
A2/A3, A5 and A6 reserve 384 slots (256 + 128). WSE reserves 4608 slots
(4096 + 512). A single argument and a full signature use the same SO offset
on a given platform. Only the declared directions are scanned or copied
into the runtime's registered signature.
Read the first `sig_count()` directions through `signature()` or `sig(i)`.
Child and CCU offsets are relative to `storage_`. The device orchestration
address is the image base plus `binary_data_offset()`.

Each `CoreCallable` starts with a 64-byte header containing the input-cache
proof. The code starts at byte 64. One direction byte per declared argument
follows the code. Use `image_size()` when copying or hashing a child and
`binary_size()` for the executable extent. Validate the complete child before
reading its directions or the next child.

Rebuild the Python bindings and runtimes together and regenerate serialized
`ChipCallable` images on every platform. The protocol version is unchanged.
The scene test cache fingerprints the serialized layout and uses a new key.

All four backends recognize bit 0 (`ORCH_CALENDAR_RESOURCES`). Only A5
advertises it and accepts nonempty lists between outer kernels and Graph
invocations, or between kernels in a single recording. The `graph_begin`
callback takes a borrowed `ResourcePredecessors` argument by value.
A2/A3 and A6 pass a zero mask. A2/A3, A6 and WSE reject nonempty lists
at submission. A zero count follows the backend's ordinary submission rules.
Use `rt_submit_wse_task` for WSE placement.

### Path resolution

`simpler_setup/environment.py::PROJECT_ROOT` returns one of two layouts depending on how the package was installed:

| Install mode | `PROJECT_ROOT` | Where `src/` lives | Where `build/lib/` lives |
| ------------ | -------------- | ------------------ | ------------------------ |
| `pip install .` (wheel) | `<site-packages>/simpler_setup/_assets/` | `_assets/src/` | `_assets/build/lib/` |
| `pip install -e .` (editable) | repo root | `<repo>/src/` | `<repo>/build/lib/` |
| Source tree without install | repo root | `<repo>/src/` | `<repo>/build/lib/` |

The resolver uses `importlib.resources.files("simpler_setup") / "_assets"`. If `_assets/src/` exists there, it picks that; otherwise it falls back to `Path(__file__).parent.parent` (repo root). All compilers (`runtime_compiler`, `kernel_compiler`, `runtime_builder`) consume `PROJECT_ROOT` and stay agnostic to install mode.

### Python package layout

| Package | Where on disk | What it ships in wheel |
| ------- | ------------- | ---------------------- |
| `simpler` | `python/simpler/` | Every module, including the runtime API and the four transitional compiler/toolchain modules |
| `simpler_setup` | `simpler_setup/` | Test framework + authoritative copies of the four transitional files |
| `_task_interface` | built from `python/bindings/` | Top-level nanobind extension (.so) |

**Migration direction:** existing `from simpler.{kernel_compiler,runtime_compiler,toolchain,elf_parser} import ...` should move to `from simpler_setup.{kernel_compiler,...} import ...`. The `simpler_setup` copies are authoritative. Both copies ship because `wheel.packages` includes both packages and there is no `wheel.exclude`; deletion of the transitional modules requires migrating their callers.

## Cross-Platform Preprocessor Convention

When preprocessor guards are used to isolate platform code paths, the `__aarch64__` block must be placed first:

```cpp
#if defined(__aarch64__)
// aarch64 path (must be first)
#elif defined(__x86_64__)
// x86_64 host simulation path
#else
// other platforms
#endif
```

## Example / Test Layout

Every example and device test follows this structure:

```text
my_example/
  test_my_example.py     # @scene_test class (CALLABLE + CASES + generate_args + compute_golden)
  kernels/
    aic/                 # AICore kernel sources (optional)
    aiv/                 # AIV kernel sources (optional)
    orchestration/       # Orchestration C++ source
```

Run via pytest (`pytest examples tests/st --platform <platform>`) or standalone
(`python test_my_example.py -p <platform>`).

For the kernel-author contract (SPMD execution context, accessor functions,
and the gotcha around CCE topology intrinsics that breaks ports from native
CANN code), see [aicore-kernel-programming.md](aicore-kernel-programming.md).

## Build Workflow

### Initial setup

```bash
pip install --no-build-isolation -e .
```

`--no-build-isolation` is required: scikit-build-core needs the system `nanobind` and `cmake` (and any other build dep already in the venv); build isolation would hide them. The flag is also faster — no temporary build venv per install.

This builds the nanobind `_task_interface` extension **and** pre-builds runtime binaries for available toolchains into `build/lib/`. Sim platforms (a2a3sim, a5sim) are built when `gcc`/`g++` are available; onboard platforms (a2a3, a5) are built when `ccec` and the cross-compiler under `ASCEND_HOME_PATH` are available. Each architecture has its own sources, compiler target, and output directory.

### Building with MPI

`SIMPLER_NATIVE_MPI` defaults to `ON`. CMake enables Direct MPI when it finds
MPI C++ development libraries. In that build, `_task_interface` links to the
MPI shared libraries. At runtime the loader must find those libraries on
every machine importing the wheel, even for mailbox-only applications.
For an MPI installation outside the system library paths, configure the
loader search path, such as `LD_LIBRARY_PATH` on Linux, before starting Python.
Use the same MPI installation for Simpler, the launcher and `mpi4py`.

For a build without that import-time dependency, set
`CMAKE_ARGS="-DSIMPLER_NATIVE_MPI=OFF"` when building or installing Simpler.
This build supports mailbox execution. Direct MPI requires an MPI-enabled build.

### No rebuild on import

`pyproject.toml` sets `editable.rebuild = false`, so importing the package does **not** trigger a `cmake --build`. (Enabling it breaks under build isolation: the cmake path baked into `build.ninja` points into pip's deleted ephemeral env, so the next import fails with `cmake: No such file or directory` — see [Python packaging](python-packaging.md).) Therefore **any** C++ change — nanobind bindings or runtime/platform sources — only takes effect after re-running `pip install --no-build-isolation -e .`. The rebuild is incremental via the persistent cmake caches under `build/cache/` (~1-2s for a one-file change). CI should never use editable installs.

### When to rebuild

| What changed | Action |
| ------------ | ------ |
| First time / clean checkout | `pip install --no-build-isolation -e .` |
| Runtime C++ source (`src/{arch}/runtime/`, `src/{arch}/platform/`) | Re-run `pip install --no-build-isolation -e .` (or `.` for a non-editable install). Incremental via the cmake caches under `build/cache/` (~1-2s). |
| Nanobind bindings (`python/bindings/`) | Re-run `pip install --no-build-isolation -e .` (no rebuild-on-import; `editable.rebuild = false`) |
| Nothing — but `HEAD` moved (branch switch, rebase, pull, **or your own commit**) | Re-run `pip install ...`. You may have changed no compiled file, yet the tree moved out from under a binary frozen at install time. `simpler.task_interface` refuses to import on this skew (see below) rather than let struct fields read as 0. |
| Python-only code (`python/*.py`, `simpler_setup/*.py`) | Nothing to recompile (editable install) — but see the row above: once you *commit* it, the import guard keys on `HEAD`, so reinstall before the next import. |
| Examples / kernels (`examples/{arch}/`, `tests/st/`) | Nothing to recompile, just re-run — same commit caveat as the row above |
| `pto_isa.pin` changed | Re-run `pip install`. The cmake cache stamp and the `host_runtime` ccache key include the pinned PTO-ISA commit for all a2a3 onboard and a5 onboard builds, so a pin bump invalidates stale runtime objects automatically. |

`_task_interface` records the commit it was compiled from, and
`simpler.task_interface` compares it against the working tree at import,
raising when they differ. It is git-based because mtimes do not survive a
branch switch, and is deliberately keyed on the whole HEAD rather than on the
binding sources alone: a root `CMakeLists.txt`, `pyproject.toml` or nanobind
change alters the
extension without touching `python/bindings/`, and under-detecting here means
silently wrong values. The cost of over-detecting is one ~20 s reinstall, and
120 of the last 200 commits touched the ABI surface anyway — so most of those
reinstalls are ones you owed regardless, merely made visible.

Verifying that `import simpler` resolves into your worktree does **not** cover
this: under an editable install that only proves the *Python* is live, while the
compiled extension stays at whatever `pip install` produced.

The check is inert outside a source tree — a wheel has no `.git` to compare
against, and a build made without git carries an empty stamp.

A `pto_isa.pin` bump changes the communication headers compiled into
`host_runtime.so`. Install-time runtime builds and run-time kernel compilation
both read `pto_isa.pin`.

A3 IN_DIE and A5 HNS1825 RDMA providers are always compiled for their onboard
platforms. The pinned PTO-ISA checkout supplies the A3 RDMA declarations,
including the HCCP types. The host build uses the normal C++ compiler and the
installed CANN SDK. At run time, the provider uses the CANN communication
libraries. A3 supports same-host L3 RDMA on TMR and HBG with a dedicated
Device domain. A5 RDMA requires TMR. The AICPU observer contains no AIV
intrinsics.

A5 also builds SDMA and URMA by default. Domains request their engines
explicitly with `workspace_engines`. RDMA uses a separate domain because
its window has no mapped peer VAs. See
[communication domains](comm-domain.md#4-backends).

### Runtime binary lookup

Scene tests load pre-built runtime binaries from `build/lib/`. These are produced
by `build_runtimes.py` during `pip install`, using the persistent cmake cache in
`build/cache/` to recompile only what changed. If the binaries are missing, the
runtime loader raises with a hint to run `pip install --no-build-isolation .`.

### Disk layout

```text
build/
  cache/{arch}/{variant}/{runtime}/   # runtime cmake intermediate files (persistent)
    host/                             # cmake build dir for host target
    aicpu/                            # cmake build dir for aicpu target
    aicore/                           # cmake build dir for aicore target
  lib/{arch}/{variant}/{runtime}/     # runtime final binaries (stable lookup paths)
    libhost_runtime.so
    libaicpu_kernel.so
    aicore_kernel.o                   # or .so for sim
  {wheel_tag}/                        # scikit-build-core's top-level cmake (e.g. cp39-cp39-linux-x86_64)
                                      #   builds the _task_interface nanobind module
```

All three subdirs are siblings under `build/` and ignored by `.gitignore`. `rm -rf build/` clears everything.

## Dynamic Kernel Compilation

Kernels are compiled externally by `KernelCompiler` and uploaded to the device at runtime:

```python
from simpler_setup.kernel_compiler import KernelCompiler

compiler = KernelCompiler(platform="a2a3sim")
kernel_binary = compiler.compile_incore("path/to/kernel.cpp", core_type="aiv")
```

CPU simulator kernels select their PTO instruction family from the platform:
`a2a3sim` defines `PTO_CPU_SIM_TARGET_A2A3`, `a5sim` defines
`PTO_CPU_SIM_TARGET_A5`, and `wsesim` defines `PTO_CPU_SIM_TARGET_LINX`. Simulation kernels force-include
`pto/cpu/target_config.hpp` from the supplied `pto_isa_root` checkout, or from
the managed pinned checkout when `pto_isa_root` is omitted. An explicit root
selects that checkout's headers and ISA revision. The selected family
controls instruction semantics and the simulator memory profile, without a
`PTO_CPU_SIM_ARCH` override or an initialization call in the kernel.
An ISA checkout without this interface fails compilation. Compiler flags,
compiler logic, and the ISA pin participate in the managed kernel cache keys;
previous artifacts are rebuilt after the interface or pin changes.
Each compiled kernel also exports `simpler_cpu_sim_target()` through
`cpu_sim_target.h`, returning the platform name (`a2a3sim`, `a5sim`, or `wsesim`).
The simulator loader checks this marker before resolving
the kernel entry or registering hooks. It rejects prebuilt kernels from the
other family, unknown families, and older kernels without a marker; rebuild
those kernels for the destination platform.

The compiled binaries are packed into a `ChipCallable` (orch SO + each
child `CoreCallable`) and registered once via
`DeviceRunner::upload_chip_callable_buffer(callable)`, which fixes up each
child's `resolved_addr_` and returns the address of the ChipCallable header.
The registration derives each child's address from that header and the child's
recorded offset. The Host keeps the object addresses indexed by `func_id`.
TMR also exposes this table to its device scheduler. Onboard TMR appends it to
the aligned callable image, and simulation reuses the local object addresses.

HBG resolves kernel entries on the Host at every bind, including cache hits.
A2/A3 bind ordinary entries to the task payload and Graph child entries to the
current launch. A5 and A6 bind entries to Calendar dispatches. WSE binds the
local function and execution mode when it builds the launch plan. No HBG
device receives a registration table.

Onboard HBG retains compact argument directions on the Host. Simulation
reads each local `CoreCallable` directly. Only tasks selected for capture
receive a signature. Changing the dump level does not require registration.

## Features

- **Three programs compile independently** with clear API boundaries
- **Full Python API** via nanobind with torch integration
- **Modular design** enables parallel component development
- **Runtime linking** via binary loading

### Communication context ABI query

`simpler.task_interface.COMM_CONTEXT_ABI` exposes the native tuple
`(sizeof(CommContext), offsetof(rankId), offsetof(windowsIn), offsetof(windowsOut))`.
Artifact loaders can compare it with the layout embedded by their compiler
before preparing workers. Rebuild the native extension and its consumers
together when these values change. The query describes the compiled layout;
it does not initialize devices or create a session.
