# WSE test configurations

The standard runtime provides one 144-Core Device per L2 with four PEs
per Core and one GM domain per Device. Select a subset such as 120 Cores
through Block placement on that runtime. The
[DSv4.1 Retrieval test](../host_build_graph/dsv41/README.md#single-device-retrieval)
uses this standard configuration.

The standard model has 100 MiB of SRAM per Core with 256 KiB reserved for
the runtime. Tests that require four 30-Core Devices in one GM domain
share `l25_c1_reuse_30core.json`. It provides 160 MiB per Core, including
a 2 MiB runtime reserve for the descriptors needed by the
[DSv4.1 40-layer case](../host_build_graph/dsv41/cases/multilayers/l0_l39/tensor-shapes.md).

The configuration is a CMake input selected explicitly through
`SIMPLER_WSE_CONFIG_FILE`, not a setting modified while Workers are running.
Use independent caches and library directories without overwriting canonical
libraries or the shared configuration. The PE runtime and CPU context come
from the current checkout's standard build; the Host runtime is rebuilt with
the selected test configuration. Actual paths and SHA256 hashes are recorded
in the external work directory's `profile.json`.

Build the standard WSE target in the checkout-local venv, then run from the
repository root:

```bash
python -m tests.st.wse.build_profile \
  --config tests/st/wse/configs/l25_c1_reuse_30core.json \
  --build-root /tmp/wse-l25-30
```

This builds the 30-Core Host runtime and checks that Core0 through Core29 have
valid memory windows, Core30 is rejected, and Core29 supports a real memory
roundtrip. Ordinary 144-Core tests continue to use the canonical runtime.

Migration validation scripts select the same explicit model:

```bash
python -m tests.st.wse.build_profile \
  --config tests/st/wse/configs/l25_c1_reuse_30core.json \
  --build-root /tmp/wse-l25-30 \
  --run <work-directory>/l25_c1_reuse/run_layer.py -- \
  --through full --run-id fresh-30core-run
```

The script runs in its own process with the selected libraries; arguments
after `--` belong to the script. Keep source work, genuine inputs and run
records externally. Do not commit compiled libraries or sample datasets to
this configuration directory or relabel historical captures as current-branch
acceptance.

Repository regression entry:

```bash
python -m pytest tests/st/wse/host_build_graph/test_hardware_profile.py \
  --platform wsesim --device 0 --max-parallel 1 --require-pto-isa
```

DSv4.1 uses the standard 144-Core profile on one L2 Device. The full-size
Q case has 120 logical owners arranged in eight ordered LI groups of 15
stripes. The default physical Core for owner `o` is
`36 * (o // 30) + o % 30`. See the
[DSv4.1 placement rules](../host_build_graph/dsv41/README.md).

```bash
python -m pytest tests/st/wse/host_build_graph/dsv41/cases/q/test_q.py \
  -k routes_default --platform wsesim --manual include --runtime host_build_graph --device 0
```
