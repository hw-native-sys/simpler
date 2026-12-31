# Native CCU module and three-Event contract

A `ChipCallable` packages native HCOMM CCU definitions alongside its AIV
functions. The module owns the communication algorithm and request control flow;
the runtime owns registration, per-execution parameters, Events and completion.
The C/POD interface is in `src/a5/platform/include/comm/ccu/ccu_native_abi.h`.
Modules, bindings, runtime libraries and device kernels must be rebuilt together.

## Building a Host module

Use the same `KernelCompiler` instance for AICore kernels, orchestration and
native CCU modules. `CCUToolchain` lives beside `CCECToolchain` in
`simpler_setup.toolchain`; `KernelCompiler.ccu` shares the selected Host G++
compiler with Host orchestration, including the sanitizer compiler selection.
Native CCU builds require `platform="a5"`. Other platforms keep `ccu=None`
and reject CCU queries/builds. Constructing an A5 compiler does not discover
CCU dependencies until a CCU query or build needs them.

Set `ASCEND_HOME_PATH` to the CANN installation for the Linux Host that will
load the module. Discovery searches both the installation root and the current
Host's architecture subdirectory for each required header and library. A build
or cache-token query may fetch the pinned PTO-ISA checkout if a usable local
checkout is unavailable.

For C++ primitives, include `comm/ccu/ccu_sdk_primitives.h` and use
`namespace ccu = simpler::ccu::primitives;`. CANN 9.3 builds can expose the
same API under either `AscendC::ccu` or `hcomm::ccu`. The header resolves
the names from the selected SDK at compile time.

When switching between SDKs in an editable checkout, start a fresh shell
for each SDK, activate the project venv and use a separate build cache per
installation. For example, from the project root with a weekly SDK:

```bash
source /path/to/weekly-build/install/cann/set_env.sh
source .venv/bin/activate
python simpler_setup/build_runtimes.py --platforms a5 --cache-dir build/cache/weekly-build
```

The build stages the selected A5 runtimes in `build/lib`. Recompile the
native modules with the same SDK and start a new Python process. Use
separate checkouts for concurrent runs with different SDKs.

```python
from simpler_setup.kernel_compiler import KernelCompiler

compiler = KernelCompiler(platform="a5")
module_bytes = compiler.compile_ccu("native_ccu.cpp")
# Use compiler.compile_incore(...) and compiler.compile_orchestration(...)
# for the other parts of this callable.
# Pass ccu_modules=[module_bytes] to ChipCallable.build().
```

`compile_ccu()` generates `ccu_manifest_identity.h`, compiles and links the
sources, and returns the complete Host shared-library bytes. Each invocation
uses a private temporary directory, removed on success or failure. Optional
`build_dir` selects its parent directory, which must already exist.
`extra_sources`, `extra_include_dirs`, `extra_compile_flags` and
`extra_link_flags` support modules with multiple translation units and custom
build inputs. Queries and builds resolve relative paths and options from the
caller's working directory. CCU modules retain their full `.so`; AICore kernels retain the
existing ELF `.text` extraction into `CoreCallable` children.

The sources still provide the native kernel entries and the manifest factory.
Include `ccu_manifest_identity.h` and copy its two arrays into the manifest:

```cpp
std::memcpy(manifest.sdk_build_id, simpler::ccu::sdk_build_id, sizeof(manifest.sdk_build_id));
std::memcpy(manifest.pto_isa_build_id, simpler::ccu::pto_isa_build_id, sizeof(manifest.pto_isa_build_id));
```

### Caller-owned compilation and caching

Code generators such as PyPTO can keep their compiler invocation and cache.
`compiler.get_ccu_include_dirs()` and `compiler.get_ccu_library_paths()` expose
paths, while `compiler.ccu` exposes the base compiler and flags, corresponding
to the AICore toolchain interface. `compiler.ccu_compile_cache_token()` returns
the effective ordered inputs, including selected sanitizer flags, working
directory, manifest identity header and content fingerprints. Pass the same extra flags and include
directories to the token query and to `compile_ccu()` if using simpler to build.

For an external build, use the effective inputs from that token:

```python
from pathlib import Path
import subprocess

from simpler_setup.kernel_compiler import KernelCompiler

compiler = KernelCompiler(platform="a5")
config = compiler.ccu_compile_cache_token()
build = Path("build/ccu").resolve()
build.mkdir(parents=True, exist_ok=True)
(build / "ccu_manifest_identity.h").write_text(config["manifest_identity_header"], encoding="ascii")
source = str(Path("native_ccu.cpp").resolve())
compile_args = [
    config["cxx_path"],
    *config["compile_flags"],
    f"-I{build}",
    *(f"-I{path}" for path in (*config["include_dirs"], *config["extra_include_dirs"])),
]
# Before each cache lookup, scan every source, including system headers.
subprocess.run(
    [*compile_args, source, *config["link_flags"], "-M", "-MF", str(build / "native_ccu.d"), "-MT", "native_ccu"],
    check=True,
    cwd=config["working_directory"],
)
# On a cache miss:
subprocess.run(
    [*compile_args, source, *config["link_flags"], *config["library_paths"], "-o", str(build / "native_ccu.so")],
    check=True,
    cwd=config["working_directory"],
)
```

The cache token is not a complete module cache key. Combine it with the paths
and content digests of every source and prerequisite in the dependency rules,
plus other caller-owned build inputs. Run a fresh scan using the same flags,
include paths and working directory as the build. Use `-M`, since `-MM` and
`-MMD` omit system headers such as the C++ standard library. This catches
changes to header contents and header resolution. `dependency_digests` lists
the files already fingerprinted by the query, including the compiler, SDK,
ABI and selected runtime libraries. Individual UBSan checks such as
`-fsanitize=signed-integer-overflow` also fingerprint their UBSan runtime.
The query links an empty shared module with the build's ordered flags and SDK
libraries, then fingerprints the inputs reported by GNU ld (bfd), including
archives selected through custom `-L` directories and files referenced by
linker scripts. Other linkers are rejected because their trace may omit archives
from which the empty probe extracts no members. The probe does not execute the
module; source and other caller-owned inputs still belong in the module key.
The probe permits unresolved symbols and omits `--no-undefined-version`, since
it has no user symbol definitions. Real module builds keep the original flags,
including version-script export checks. Response files retain their original
arguments in the returned configuration and real build command.

Pass `library_paths` directly to the linker to use the exact SDK libraries
fingerprinted by the query. CPU options such as `-march=native`, `-mcpu=native`
and `-mtune=native` are rejected; use an explicit CPU target when needed.
Deploy the complete shared-library bytes in callable order. At load time the
dynamic loader must be able to find the matching CANN/HCOMM libraries, for
example through the CANN environment setup on the deployment Host.

## Packaging and validation

A module exports one entry, which must not throw:

```c
const SimplerCcuModuleManifest *simpler_ccu_module_manifest(void);
```

The returned manifest is immutable and contiguous. Kernel and string tables
use checked byte offsets from its base. The loader checks lengths, integer
overflow, table overlap, entry symbols, parameter alignment, capabilities and
SDK/PTO-ISA build identities. The generated header and runtime validation use
the same SDK and pinned PTO-ISA header digests.
The manifest declares ABI version 2, with domain-logical channel indexing.
The loader rejects older versions and incompatible structure sizes. Each kernel
record declares `required_rank_count`; zero permits a dynamic domain size.

The package preserves exact opaque module bytes. The native loader opens them
using an executable anonymous Linux memfd (or a private unlinked file in
`TMPDIR`) and `RTLD_NOW | RTLD_LOCAL`. Its file descriptor
remains alive until after `dlclose`, preventing reuse of a live `/proc/self/fd`
path. Cache identity includes exact bytes, manifest and build identities; a
candidate is validated before sharing an existing owner.

Kernel records concatenate in module-package order and record order. Their
zero-based position is the callable-local `ccu_id`. Each kernel has one local
control resource set. Module-local kernel IDs are metadata, unique within each
module, and do not select device resources. There is no user group,
mission-index translation or separate instance table.

## Registration topology

`Worker.register(ChipCallable)` stores definitions without acquiring CCU hardware
resources. Allocate a domain with `workspace_engines=("ccu",)`, then explicitly
register selected definitions through `domain.get_or_register_ccu(handle, ccu_id=..., worker=...)`.
Each registration belongs to one target L2 Worker, which must be a domain member.
Only that Worker needs the callable definition and receives the registration request.
`worker` is the L2 Worker ID used for submission, not the domain-logical rank.
The domain caches registrations by target Worker, selected module content, entry and build ABI identity,
plus the registration configuration. Unrelated modules elsewhere in a callable
do not change this key. The callable-local `ccu_id` remains registration configuration
because the native build binding exposes it; the same definition at different
callable-local IDs therefore has separate registrations until explicit alias routing
is supported. Repeated calls reuse that domain instance's registration; releasing and recreating the
domain invalidates the old handles even when its name and members are unchanged.
Domain creation does not register kernels, and registration does not launch them.
Complete all cache-miss registrations before the first task submission in an
orchestration run, following the existing direct-control ordering rule.

```python
ag_a = domain_a.get_or_register_ccu(chip, ccu_id=0, worker=rank)
ag_b = domain_b.get_or_register_ccu(chip, ccu_id=0, worker=rank)
reduce_b = domain_b.get_or_register_ccu(chip, ccu_id=1, worker=rank)
orch.submit_next_level(chip, args, config, worker=rank,
                       ccu_bindings=(ag_a, ag_b, reduce_b))
```

For a group, provide a dictionary from submitted Worker ID to that Worker's
registration sequence. Every submitted Worker must have an entry; an empty
sequence means no local CCU missions. Each binding must belong to a live domain
and must have been registered on the submitted Worker. Algorithms,
not the runtime, determine whether all domain members need to issue requests.
The runtime does not infer bindings from scalar arguments. Multiple domain
contexts and repeated occurrences of the same context are allowed.

Bindings select `(domain, ccu_id)` directly, with no separate device slot space.
Conflicting definitions at the same domain and ID are rejected. A registration
referenced more than once in a submission produces one mission execution.
An explicitly acknowledged, clean registration failure permits retry. An unknown
registration outcome poisons the domain to prevent unsafe reuse. The backend uses
a single-member registration communicator for local program resources while
retaining the full domain channel table and logical rank in the kernel binding.

The native definition must not throw and has this signature:

```c
int32_t entry(const SimplerCcuRegistrationBinding *binding);
```

Query and registration receive the same one-element array `{&binding}`.
The Host binding contains domain-logical rank and size, callable-local `ccu_id`,
a channel table indexed by domain-logical rank, and three distinct opaque Event handles:
ready, trigger and done. Self and unused channel entries are zero. Each Event
uses bit 0. SDK handles are not device addresses.

Domain member order determines logical rank: `[0, 2]` and `[2, 0]` have
different channel orders. The base communicator mapping remains internal.
The backend supports at most 64 ranks. Simpler acquires peer channels on the
domain's HCOMM subcommunicator and passes the peer handles to PTO-ISA's
`QueryCcuChannelsDie` to verify they share one IO die. Simpler maps the handles
back to logical ranks. Missing links, unsupported die placement or insufficient
HCOMM resources fail explicitly. The backend never substitutes a ring.
The native kernel chooses its peer from the channel table.

## Windows and device workspace

`allocate_domain(..., workspace_engines=("ccu",))` allocates W. Each owner
queries its window token through PTO-ISA's `CcuDevice::MemToken`. Domain
members exchange the address, valid byte range, token and physical L2 rank.
An empty workspace configuration requests no CCU resources. The Python
domain association prepares no callable registration. The native window
allocator never launches CCU programs. CCU Host windows and RDMA combinations
are currently unsupported.

`CommContext.workspaces[CCU] = {addr, size}` points to a
`SimplerCcuWorkspace`. Its W table remains valid throughout the window's
lifetime. Each `CommCcuWindow` supplies owner CCU address, range, token and
L2 rank. These addresses differ from imported AIV mappings in `windowsIn`;
URMA descriptors cannot substitute for CCU credentials.

At the execution boundary the workspace also references the current run's
ordered control table and `run_generation`. Each control contains the
parameter slot's address, size, alignment and token plus ready/trigger/done
device Event descriptors. Host-only module owners, streams, SDK handles and
registration caches stay on Host. `CommContext` has no CCU-specific top-level
fields and is 1104 bytes in this build.

AIV kernels build a request and submit it through the common communication API.

```cpp
const auto request = CcuTrigger(comm_ctx, ccu_id, call_args);
const bool submitted = send_request_entry(async_ctx, request);
```

The typed builder snapshots positional `CcuCallArg` values. Each window expands
to its owner address plus byte offset and its W token. Scalars occupy one word.
The kernel supplies peer indices as domain-logical ranks within the channel
table. The module declares the expanded size and consumes the words in order.
`CcuTrigger(comm_ctx, ccu_id, data, bytes)` borrows a prepacked buffer until
submission returns. Neither builder writes the mission slot or fires the gate.

Submission checks the current control at `workspaces[CCU] -> controls[ccu_id]`
including its generation, event descriptors, alignment and parameter size.
Invalid arguments or failed completion admission leave the slot and gate
untouched. PyPTO's typed `submit_ccu_mission` uses this same submission path.

## Prepare and activation

Prepare allocates an independent parameter buffer P, queries its token with
`CcuDevice::MemToken` and builds descriptors and launch arguments for each
execution. Preparing B while A executes does not clear Events, write A's P,
change a domain's active controls or launch B.
Each preparation retains its own generation and resource references.

`SimplerCcuLaunchArguments` contains two 64-bit launch words:

| Word | Value |
| ---- | ----- |
| 0 | `parameter_addr` |
| 1 | `parameter_token` |

`HcommCcuGetTaskArgsNum` must report 2. P's token authorizes reading P; W tokens
arrive dynamically in P and authorize actual data windows. They have separate
lifetimes and are not interchangeable.

For Direct MPI, a binding identifies the domain allocation, registration and
definition on a particular L2. The owning L3 submits the binding to a member
on its host. Each L2 uses a fresh dispatch ID for both the prepared CCU
workspace and its native run, including the first task. Behind an ordinary
run, a CCU successor may validate its arguments but creates its native run
set only on activation. This keeps a failed CCU rollback from interrupting
an ordinary run that still uses Host storage and has no CCU stop barrier.
Other pairs may overlap preparation. When either task uses CCU, the L2
defers launch until the predecessor has retired.

L2 starts a CCU run set only after the predecessor's ordinary work, asynchronous
completion records and CCU streams have retired and the local chip run has
reached `NATIVE_PREPARED`. Activation permission alone can arrive before Host
orchestration. Resource waits retain the plan without starting missions.
L2 checks peer cancellation again after preparation. One decision governs
unlaunched runs, whether Python requests abandonment, native preparation
raises, or polling delivers a cached result. The cached result determines
why the run stopped. The rollback proof determines which resources may
be released.

- A peer cancellation ends just the cancelled entry when neither CCU nor
  computation started, native rollback is confirmed, and discarding the
  unstarted set and releasing the Host mappings both succeeded. Publish
  failure once, keep admission open and deliver earlier results normally.
- A preparation failure remains the primary error even when cancellation
  arrives after rollback. A cleanup failure is reported alongside it.
  Preserve both error codes ahead of optional context in the mailbox.
- Unconfirmed rollback retains the set and mappings. Failed cleanup
  retains remaining owners. Both require closing admission and coordinating
  recovery with peers, as does a failure after launch.

Activation resets and confirms local Events, launches the locally selected
missions, and publishes each domain's sparse `ccu_id` control table. Missing
entries fail device lookup. All selected missions belong to one execution collection. The
prepared run's workspace is also passed directly into its AICPU runtime image.
Preparing a successor does not change that pointer.

Every L2 execution's AICPU initialization waits for its local required READY
Events, clears and confirms them, then admits AIV work. Startup has a bounded
timeout and propagates initialization failure. Host does not perform a READY
roundtrip and the runtime adds no cross-rank READY barrier. Cross-rank
synchronization belongs to the user's CCU algorithm.

## Completion and retirement

The runtime records READY immediately before entering the native instruction definition.
The definition owns its initialization, trigger waits, communication, completion,
loop and normal exit. READY indicates the mission has started. It does not
represent the user definition's initialization or any peer's readiness.
Resource sizing and registration use the same READY prefix and user definition.
Modules declare the THREE_EVENTS capability and the two launch words above.

The code generator (for example, PyPTO) supplies the native instruction
definition and the matching AIV caller. Simpler registers and launches the
definition through HCOMM on the domain's existing resources. The two launch
words and the done Event differ from the program-specific launch arguments
and completion records used by PTO-ISA's `RegisterCcu` and `LaunchCcu`.

1. The submitting AIV registers the asynchronous done condition and publishes
   parameters to P before calling PTO-ISA's `CkeTrigger`. The ISA encodes the
   gate write and orders its visibility. Launch does not select an AIV block.
2. The native kernel consumes trigger, reads P, executes the request and publishes
   done with output visibility. It can then wait for another request or return.
3. The TMR AICPU scheduler or the HBG AICore observer consumes done and confirms
   the clear. Dependent tasks require both ordinary task completion and retirement
   of the asynchronous condition.
4. At L2 END, Host finishes the execution collection only after all asynchronous
   requests have completed and every associated mission has confirmed termination.
5. Host allows a 1 ms natural-exit wait after L2 completion. If a mission
   remains resident, `stop_completed_stream` calls `aclrtStreamAbort`, then
   requires a successful `aclrtStreamQuery` reporting `COMPLETE`. Only confirmed
   termination permits releasing this run's parameters and controls. Expected
   shutdown does not turn successful request execution into an error.

Each L2 communication owner keeps a pool of ordinary CCU mission streams.
Registration creates the kernel program and Events; activation borrows one stream
per unique mission, creating more only when the idle pool is exhausted. Streams
return to the pool after confirmed termination, retain their identities between
runs, and are destroyed during L2 finalization after the registration
communicators and their HCOMM threads are released. Each registration caches its
HCOMM thread binding for each pool slot it uses. A new launch checks the borrowed
stream is complete; it does not register the kernel again.

`aclrtStreamAbort` does not destroy a stream. The Ascend 950 runtime
[implementation](https://github.com/hicann/runtime/blob/8f16f26e162fd995ceb36c7c51d4c65414cc3063/src/runtime/core/src/stream/stream.cc#L1291)
waits for device abort completion, clears task resources and queues, then restores
normal stream state. The HCOMM backend additionally checks the returned stream
state. Normal execution adds no common cross-rank mission-stop barrier; the
algorithm must make its request completion safe before the local L2 execution
ends. Terminal cleanup after failure separately coordinates all participating
chips before freeing storage.

A missing trigger or done is an execution failure, not an expected shutdown.
Stream query errors retain their device error in platform diagnostics.
Failure closes admission permanently. Successful abort plus stream-completion
queries allow terminal cleanup without restoring admission or erasing the
original run error. The abort covers every attempted launch, including one
whose SDK call returned an error. Unconfirmed termination retains modules,
Events, P, W and streams. A prepared successor cannot activate or reset its
predecessor's Events.

A child reports the first CCU failure with its lane closed and fails the
remaining request frames in that batch. It retains the run owners. The parent
sends `_CCU_CONFIRM_PRODUCERS_STOPPED` to every chip. Each chip closes
admission and confirms its native trigger producers have stopped while
retaining prepared carriers and their borrows. The parent then sends
`_CCU_STOP_MISSIONS` to abort the missions and confirm their streams have
stopped. After all chips acknowledge, the parent grants reclamation.
Mailbox workers observe a release flag on the next owner-cleanup control
or shutdown. Direct MPI workers acknowledge a third control after reclaiming
their prepared storage. A cancelled, unlaunched MPI successor can report
`RETAINED` while reclamation is fenced. This fails the task without
writeback so the parent can start the stop protocol. The chip keeps the
preparation and Host mappings until the third control. Only `CANCELLED`
confirms ordinary retirement. A retry visits only unconfirmed participants in the
current phase. A duplicate request returns its previous success.
If an acknowledged stream abort still reports RUNNING, a
later close resumes the outstanding phase and queries the remaining streams.
A failed SDK call retains the affected owner and its original error.
Public SDK success is the ownership boundary; simpler does not inspect
or release SDK-internal physical resources. SDK-owned assigned instances are
reclaimed through communicator destruction rather than a second instance
destroy. A visible cleanup error preserves the remaining simpler owners.

Different AIV blocks can submit successive requests to the same mission. Each
mission has one parameter slot and three Events. Callers must wait for full
asynchronous task completion before reusing the slot. The runtime does not
queue competing requests or guarantee conflict detection. Independent missions
can execute concurrently.
