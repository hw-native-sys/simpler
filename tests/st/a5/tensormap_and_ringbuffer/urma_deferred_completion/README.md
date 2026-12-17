# URMA deferred completion validation

These A5 `tensormap_and_ringbuffer` transfer regressions run two or three ranks with a registered
communication window. Every transfer is followed by an add-one consumer that
depends on the transfer output. Both the copied bytes and consumer result are
checked against a host golden.

| Test | Transfer | Submissions per producer |
| ---- | -------- | ------------------------ |
| `TestUrmaGet` | TGET from peer input | 1 |
| `TestUrmaPut` | TPUT to peer receive window, then dependent TGET readback | 1 |
| `TestUrmaGatherPut` | Gather PUT to the peer receive window, contiguous GET into local registered readback, then an add-one consumer | 2 disjoint transfers per AIV with a session built for each request |
| `TestUrmaNativeWait` | Both siblings post A through Simpler, rendezvous, then submit B through native ISA, poll their own row and wait on B | 1 deferred and 1 native request per lane and direction on the same jetty |
| `TestUrmaMultiPeerSession` | Three ranks reuse a session for tensor and Gather PUTs to the right neighbor, contiguous GETs from the left, and a tensor GET to read back both PUTs | Checks registered queue rows and rank-specific data |
| `TestUrmaRepeatedFetch` | TGET from peer input | 16 |
| `TestUrmaRepeatedPut` | TPUT plus dependent readback | 16 |
| `TestUrmaChunkedFetch` (temporarily skipped) | Static-shape TGET of 256 MiB + 32 KiB | 1 logical request, split by the adapter |
| `TestUrmaChunkedPut` (temporarily skipped) | Dynamic-shape TPUT of 256 MiB + 32 KiB plus dependent readback | 1 logical request, split by the adapter |

The lifecycle test requires three devices for two overlapping two-rank domains:
AB uses members `[0, 1]`, and BC uses `[1, 2]` or `[2, 1]`. Both domains stay live
while TGET and TPUT run in alternation. The test checks payloads, dependent
consumers, receive windows, and independent release and recreation in both
directions. It does not exercise simultaneous transfers across domains.

The native-wait and multi-peer cases build a `pto::comm::AsyncSession` on
each AIV. They check that each deferred entry identifies the domain workspace
and the queue row for its peer. The native-wait case checks that A and B
have consecutive CQ sequence numbers on one jetty. Between A and B each
lane waits on a zero-byte native transfer. Lane 0 posts B with immediate
`OneCqe`, and lane 1 publishes B with `DEFER_AND_SUBMIT` and `Final`.
Before the scheduler can see A, each lane calls `simpler::urma::wait_native_event` on B. The helper
polls that lane's row through B, then asks ISA to observe the published
tails for both requests.

The repeated cases check the number of registered completion entries against
the first request and the requested repeat count. Identical final tensor values
therefore cannot hide a loop that issues fewer requests.

The PUT readback is issued by the sending rank after its deferred PUT task
completes. It reads the destination region on the peer, so it does not depend
on an unsynchronized peer-side consumer. Producers are serialized per actual
queue; these cases do not claim multi-AIV shared-queue concurrency coverage.
The [concurrent AIV suite](../urma_concurrent_senders/README.md) covers
independent AIV queue groups, MIX lanes, multiple peers, and physical ring reuse.
The consumer processes full 8192-element tiles; the case builder rejects nonpositive
or unaligned extents. Large cases use approximately 512 MiB of registered window per rank plus local
output and consumer buffers. CPU regressions separately exercise counter wrap,
CQ owner phases, errors and capacity boundaries; the hardware cases do not
inject those conditions.

Chunked GET uses a fully static original tensor shape and strides; chunked PUT
uses runtime shape and strides. Both require the adapter's slices to describe
the smaller transfer with packed strides rather than retain the original extent.

## Build and run

Use a project-local venv and an A5 machine. SDMA and URMA providers are compiled by default.
Domains request URMA resources explicitly and validate their context before submission.
Reserve three devices to run the full directory, including both lifecycle cases.

```bash
python3 -m venv --system-site-packages .venv
source .venv/bin/activate
source /usr/local/Ascend/cann/set_env.sh
pip install --no-build-isolation -e '.[test]' --config-settings=build.targets=build_package_a5
python -m simpler_setup.tools.scene_test_compile \
  tests/st/a5/tensormap_and_ringbuffer/urma_deferred_completion \
  --platform a5 --manual include --require-pto-isa --compile-workers 4
mkdir -p outputs/urma/ascend
export ASCEND_PROCESS_LOG_PATH="$PWD/outputs/urma/ascend"
.claude/skills/onboard-arch-precheck/check.sh a5
task-submit --device auto --device-num 3 --timeout 1800 --max-time 1800 \
  --run ".venv/bin/python -m pytest tests/st/a5/tensormap_and_ringbuffer/urma_deferred_completion --platform a5 --manual include --device \$TASK_DEVICE --require-pto-isa --pto-session-timeout 1200 -v"
```

`TestUrmaChunkedFetch` is temporarily skipped after a device scheduler timeout in
[CI run 41609948645](https://github.com/hw-native-sys/simpler/actions/runs/41609948645).
`TestUrmaChunkedPut` is skipped pending [#3085](https://github.com/hw-native-sys/simpler/issues/3085).
The standalone runner also omits both chunked cases.
Check the build's ISA revision against `pto_isa.pin` and retain the build log
and pytest output, including each resource child result. Device logs remain
under `outputs/urma/`.

## Validation scope

The A5 onboard Daily job covers Gather PUT, contiguous GET and the other
transfer and lifecycle cases. Use the three-device command above
to run the same selection locally. RDMA remains OFF by default.

These cases request `workspace_engines=("urma",)` and obtain a checked context
with `handle.device_context(rank, workspace_engines=("urma",))`. Kernels read
`comm_workspace<CommWorkspaceKind::URMA>(*ctx)`; the SDMA demo uses its independent
descriptor. RDMA defaults to OFF when its build environment variable is unset.
