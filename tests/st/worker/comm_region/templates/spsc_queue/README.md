# SPSC queue Region Template scene tests

L3→L2 scene tests for the bound SPSC queue.

| Test | Topologies | Platforms |
| ---- | ---------- | --------- |
| [`test_l3_single_hop.py`](test_l3_single_hop.py) | L3 → L2 | `a2a3sim`, `a2a3`, `a5sim`, `a5` |
| [`test_worker_owned_queue.py`](test_worker_owned_queue.py) | L3 → L2 across two runs | `a2a3sim`, `a2a3`, `a5sim`, `a5` |
| [`test_failure.py`](test_failure.py) | L3 → L2 construction and poison | `a2a3sim`, `a5sim` |

The single-hop case creates a queue inside its orchestration callback.
The two-run case creates a Worker-owned queue and registers one Host
buffer for both sessions. Both factories bind the SPSC template.

## Contract under test

- Exact ten-scalar `SPSQ` binding, nonzero `transaction_id`, asymmetric arenas.
- Descriptor-ring exact-depth full before the peer starts, then empty after drain.
- Bidirectional variable-length DATA, zero-byte DATA, arena wrap, and padding
  retirement onto the output arena base.
- `ERROR` is a normal message: ERROR, DATA, ERROR stay live.
- One AIV-produced DATA output flushes before `publish`.
- After STOP, further input is rejected locally; one post-STOP DATA still drains.
- A Worker-owned queue refuses to reopen until the post-STOP result is
  released. A new session on the same binding delivers the second input.
  After the final drain, explicit Worker release expires the queue and
  a second release succeeds without further cleanup.
- `queue.free()` is logical and rejects later enqueue.
- Sim-only faults: positive-timeout empty peek, zero-transaction and wrong-magic
  peer construction (run fails without a trusted `transaction=` marker on the
  host exception), smashed descriptor (host observes remote abort), and stale
  output release (local poison). A2/A3 TMR can include a bounded prefix of
  the first explicit fatal message in the Python exception when the run
  publishes its diagnostic snapshot. The AICPU log retains the full message.
  The queue example also corrupts a descriptor with two live queues.
  A2/A3 simulation identifies the failed allocation by session and
  transaction. A5 simulation lacks the detail text and isolates both.
  These cases do not cover hardware cache behavior or HostVmmCopyAccess.

Success cases run on simulation and onboard platforms. Fault cases stay on
simulation.

## Run

```bash
source .venv/bin/activate
python -m pytest tests/st/worker/comm_region/templates/spsc_queue --platform a2a3sim
```
