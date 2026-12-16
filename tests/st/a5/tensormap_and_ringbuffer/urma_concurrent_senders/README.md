# URMA concurrent AIV validation

These A5 `tensormap_and_ringbuffer` tests use one communication domain and the
public deferred URMA request adapter. Rank 0 sends into disjoint remote slots,
then reads them back after PUT completion. An add-one consumer depends on the
GET output. Peer-specific payloads distinguish target ranks even when the
remote offsets are identical.

The host provisions the default `PER_PEER` workspace: one jetty for each
resident AIV and remote peer, with the provider's default queue depth. A
completion's queue row must be `peer * rowsPerPeer + session.qpIdxBase`.
Different AIVs use different rows for the same peer, and one AIV uses different
rows for different peers.

Each case has its own scene-test class and Worker. Two-rank cases use a complete
two-rank communicator; `two_peers` uses a complete three-rank communicator.
Repeated task submissions reuse one live domain. The suite does not depend on
reallocating a released URMA domain or creating overlapping subcommunicators.

| Case | Coverage |
| ---- | -------- |
| `same_peer` | Two SPMD AIV blocks submit to different slots on one peer |
| `concurrent_tasks` | Two independent AIV tasks submit to one peer |
| `mix_siblings` | Four AIVs across two MIX blocks share one domain workspace, register distinct completion rows, and transfer data to the same peer |
| `two_peers` | One AIV uses distinct per-peer queues to reach two peers with distinct data |
| `queue_wrap` | Independent tasks reuse queues; actual SQ and CQ progress must exceed their observed depths |
| `reuse_observation` | Independent submission groups can reuse queues before earlier tasks retire; reports entry counters |

## Evidence and limits

Device records report the native session's `qpIdxBase`, physical CCE block,
subblock and subblock dimension, runtime lane, queue row, SQ/CQ depths,
submitted and completed counters, and producer timestamps. Each registered
completion must carry the domain workspace and the queue row for the submitting
AIV and peer. The two-peer case checks that both queues advance and each remote
address equals its peer MR base plus the requested offset.

In the MIX case the physical and runtime lane IDs confirm that both AIVs in
each block perform PUTs. All four AIVs share one domain workspace and register
distinct completion rows for the same peer. A bounded rendezvous and overlapping
hardware timestamps establish concurrent execution for the first group. The
dependent GET reads back each lane's payload before the add-one consumer runs.

Completion counts are checked against the adapter's chunk size:
`ceil(bytes / (256 MiB))` per request with the default single jetty. Every
transfer record must report success and no completion error, and the final
payload and downstream consumer must match the peer-specific input.

The wrap case checks physical ring reuse. Each of the two independent senders
issues 32 requests per wave for 4097 waves. This covers up to eight queues of
depth 32768 (two AIVs per scheduler across four scheduler partitions). The
test checks actual SQ and CQ progress by physical queue row and requires
both counters to exceed their observed depths on at least one queue.
Each wave closes its own scope so completed tasks and dependency entries can
be reclaimed during the run. Explicit dependencies between waves preserve PUT
ordering and the final GET; the consumer depends on the GET output through
automatic tensor dependencies.
CPU regressions cover arithmetic rollover and injected errors separately.
`reuse_observation` reports submitted-minus-completed counters at task entry;
zero is valid and does not constitute evidence of an outstanding request.
The suite does not claim that a delayed completion implies DMA is still active.

The 32-word device record stores the domain workspace address in word 5 and
peer 1's SQ/CQ progress in words 10–13, 16–17 and 19. Words 14 and 22 hold
peer 2's submitted counts after and before the requests. Word 18 holds the
runtime lane; 23 is `rowsPerPeer`; 24–25 are the actual
completion rows for peers 1–2; 26–27 are their remote addresses; 28 is the remote
offset; 29–30 are their MR bases; and 31 is the completion error code.
Word 21 holds the physical subblock dimension.

## Run

Build the A5 package with the repository's pinned ISA in a project-local venv.
Use the onboard architecture precheck and the device queue:

```bash
python -m simpler_setup.tools.scene_test_compile \
  tests/st/a5/tensormap_and_ringbuffer/urma_concurrent_senders \
  --platform a5 --manual include --require-pto-isa --compile-workers 4
mkdir -p outputs/urma_concurrent/ascend
export ASCEND_PROCESS_LOG_PATH="$PWD/outputs/urma_concurrent/ascend"
.claude/skills/onboard-arch-precheck/check.sh a5
task-submit --device auto --device-num 3 --timeout 1800 --max-time 1800 \
  --run ".venv/bin/python -m pytest tests/st/a5/tensormap_and_ringbuffer/urma_concurrent_senders --platform a5 --manual include --device \$TASK_DEVICE --require-pto-isa --pto-session-timeout 1200 -v"
```

Select an individual case with `--case same_peer` or another name from the table.
Preserve the exact simpler/ISA/CANN revisions, runtime artifacts, device IDs,
resource-child results, and device logs with the acceptance report. A skipped or
unexecuted case is not hardware acceptance.
