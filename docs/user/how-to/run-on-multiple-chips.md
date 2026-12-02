# How-to: run on multiple chips

One host driving several chips is **L3**. The single-chip API you already know
still applies; L3 adds a host-side orchestration function that submits one task
per chip, plus optional Python "sub worker" callables for post-processing.

Worked examples live in
[`examples/workers/l3/`](../../../examples/workers/l3/README.md), whose README
enumerates what each one demonstrates.

## The lifecycle

Launch a local L3 application with two L2 chip ranks and one Python subworker.
The launcher builds the topology and calls the application's `main()` on the
L3 rank. The application gets its ready Worker through `Worker.current()`.

```bash
python -m simpler.mpi_direct_supervisor --local-devices 0 1 --sub-workers 1 \
  --platform a2a3sim --runtime tensormap_and_ringbuffer --app app.py
```

```python
from simpler.worker import Worker

def main():
    worker = Worker.current()
    chip = worker.register(chip_callable)
    postprocess = worker.register(check_output)

    def orchestrate(orch, args, cfg):
        orch.submit_next_level(chip, chip_args, worker=0)
        orch.submit_sub(postprocess, output_args)

    worker.run(orchestrate, args, config)
```

Here `chip_callable`, `check_output`, the arguments and the configuration
come from the application. The launcher closes the Worker and collects rank
teardown reports after `main()` returns. Registration returns after eligible
children have installed the callable. The `worker=` argument is a logical
child ID assigned by its parent. [Directed NEXT_LEVEL Scheduling](../../directed-next-level-scheduling.md)

## Collectives across chips

Cross-chip collectives run through a **communication domain**: a symmetric
memory window that every participating rank can address. Allocate it inside the
orchestration function, as a context manager, and index it by *domain-local*
rank:

```python
def orch_fn(orch, _args, cfg):
    with orch.allocate_domain(
        name="default",
        workers=list(range(nranks)),
        window_size=window_size,
        buffers=[CommBufferSpec(name="scratch", dtype="float32",
                                count=elems, nbytes=scratch_nbytes)],
    ) as handle:
        for i in range(nranks):
            domain = handle[i]          # domain-local rank i
            ...                         # build per-rank args, submit per chip
```

A worker can belong to more than one domain, and each domain gets its own window
slice. Full semantics — allocation, lifetime, the rank map, and what happens
when you ask for a domain a worker is not in — are in
[Communication Domains](../../comm-domain.md).

Application kernels implement collective algorithms on these windows. The A3
backend obtains peer mappings through CANN ACL runtime interfaces. Device
mapping capabilities and the participating hardware determine which peer
loads are possible. [Communication Domains](../../comm-domain.md)

## Placement and data access

- **Same-host L3 supports `--enable-chip-swimlane`.** Each chip child writes
  under `rankN/dN`; cross-rank merging requires detail level `4` (the bare
  flag's default). Automatic merging across NETWORK1/L4 is rejected because
  those captures need a node namespace. See [Chip Swimlane Profiling](../../dfx/chip-swimlane-profiling.md).
- **Multi-host L4 and L3 use the same MPI worker protocol.** A parent sends tasks,
  resource controls and completion traffic to its immediate children. A buffer
  allocated on another host stays with its owner. Use explicit copy operations
  for owner-held host buffers. Named POSIX shared-memory mappings require
  co-location, and global device windows require a supported physical fabric.
  [Remote L3 Worker Design](../../remote-l3-worker-design.md)

## Running

```bash
# simulation, two virtual chips
python examples/workers/l3/multi_chip_dispatch/main.py -p a2a3sim -d 0-1

# hardware
pytest tests/st/worker/collectives --platform a2a3 --device 4-7
```

On shared machines, hardware runs should hold the devices they use rather than
racing other users for them; see [Testing](../../testing.md) for how the suites
are invoked.
