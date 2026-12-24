# Recursive single-owner scene tests

Cross-architecture private ST for the delegated-region path. This directory
is not an example, does not add public `create_region()`, and does not live
under architecture-specific `comm_region` or `worker/comm_domain` trees.

| Test | Topologies | Platforms |
| ---- | ---------- | --------- |
| [`test_l3_single_hop.py`](test_l3_single_hop.py) | L3 → L2 | `a2a3sim`, `a2a3`, `a5sim`, `a5` |
| [`test_l4_two_hop.py`](test_l4_two_hop.py) | L4 → L3 → L2 | `a2a3sim`, `a2a3`, `a5sim`, `a5` |
| [`test_fault_injection.py`](test_fault_injection.py) | L3/L4 fatal edges | `a2a3sim`, `a5sim` |

The [endpoint failure cases](test_worker_owned_endpoint_error.py) run on
A2/A3 and A5 simulators. The stream example uses two providers with the
same local resource ID. A bad payload range isolates one allocation. The
next run accesses a sibling mapping on the Host and completes a stream on
the healthy provider. A bad header tests the fallback without an identity.

Each L3 success case uses `Orchestrator.create_worker_chip_region`. Each L4
success case uses `Worker._materialize_region_instance`. Both enter the same
DRCT v2 materializer, which is the only region control path in the tree:
control commands 16 and 17 are retired and their numbers stay unassigned.

## Contract under test

- PAYLOAD and COUNTER are independent allocations; host import/close ordering is
  `import/import/close/close/release`.
- Host payload write/read and counter notify/wait.
- Provider-local views reach a real AICPU task through existing TaskArgs
  descriptor scalars.
- The same Worker session runs two complete lifecycles with increasing
  transaction IDs. Mailbox release is one-shot. Direct MPI can retry an
  unfinished release on a live route. The next release acknowledges the
  previous receipt for that provider path. The last receipt can remain until
  the session ends.

A2/A3 onboard covers the cache-maintenance call path. Direct MPI cases run on
A2/A3 simulation and are manual on hardware, including recovery after a
controlled Host failure. A5 uses mailbox in CI. Reply loss, malformed replies,
timeouts, child death, and fatal tree teardown are injected on simulators.

## Run

```bash
source .venv/bin/activate
python -m pytest tests/st/worker/comm_region/recursive_single_owner --platform a2a3sim
```
