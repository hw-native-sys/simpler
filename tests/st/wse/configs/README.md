# WSE test configurations

The shared default remains 36 Cores per reticle, with 4 PEs per Core.
`l25_c1_reuse_30core.json` is the independent original-size L25 acceptance
model: 30 Cores per reticle, four reticles and 120 Cores in total. Each Core
has 100 MiB SRAM with 256 KiB reserved for the runtime. Other settings match
the shared default.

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
roundtrip. Ordinary 36-Core tests continue to use the canonical runtime.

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

The original DSv4.1 Q `routes_default` case needs 128 distinct live owners.
Use `q_128core.json` (32 Cores per Device, four Devices) for that full-size
case; do not fold owners into the 120-Core L25 model or serialize receiver
cohorts. It uses the same SRAM, GM and reserved-space settings. Build it in a
separate directory with the same `build_profile` command:

```bash
python -m tests.st.wse.build_profile \
  --config tests/st/wse/configs/q_128core.json \
  --build-root /tmp/wse-q-128

DSV41_PROFILE=/tmp/wse-q-128/profile.json \
DSV41_FIXTURES=/tmp/wse-q-fixtures \
python -m pytest tests/st/wse/host_build_graph/dsv41/cases/q \
  --platform wsesim --manual include --runtime host_build_graph --device 0-3 \
  --basetemp /tmp/wse-q-pytest
```

The Q runner verifies Core31 is available and Core32 is rejected. Other
DSv4.1 operator cases continue to select the 30-Core profile explicitly.
