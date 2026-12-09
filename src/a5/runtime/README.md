# A5 runtimes

## Host-built graph scheduling

| Worker runtime | Scheduling | Build |
| -------------- | ---------- | ----- |
| `host_build_graph` | The host plans a Calendar for each physical lane. The AICores execute those calendars. | Default HBG runtime |
| `host_build_graph_aicpu` | AICPU scheduler threads dispatch ready work to AICores using the optimized die-local placement policy. | Explicit opt-in |

To build the optional scheduler for simulation, run the following command.

```bash
python simpler_setup/build_runtimes.py --platforms a5sim --runtime host_build_graph_aicpu
```

Use `--platforms a5` on an Ascend build host for the onboard binaries. Pass the same runtime name when compiling the orchestration and kernels and when constructing the worker.

```python
from simpler.worker import Worker

worker = Worker(level=2, platform="a5", device_id=0, runtime="host_build_graph_aicpu")
```

The vector scene checks the same four-task graph against its golden output under both runtimes. The AICPU suite also records and replays a graph with two matrix multiplications and a vector addition, and checks all three output buffers.

```bash
python -m pytest tests/st/a5/host_build_graph/vector_example --platform a5sim --runtime host_build_graph --manual include
python -m pytest tests/st/a5/host_build_graph_aicpu --platform a5sim --runtime host_build_graph_aicpu
```

See the [Calendar runtime](host_build_graph/README.md) for its image format and execution model.

See the [950PR benchmark notes](BENCHMARKS.md) for DSpark K5 and Qwen3-14B decode.
