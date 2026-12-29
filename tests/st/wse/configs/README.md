# WSE test configurations

The [standard simulation profile](../../../../src/wse/platform/config/default_simulation.json)
provides one 120-Core Device per L2 Worker and four PEs per Core. Each Core has
160 MiB of SRAM, including 2 MiB for the runtime. The [DSv4.1 operators and
layers](../host_build_graph/dsv41/README.md), L0–L39 and DSpark all use this build.

The platform supports up to 144 Cores. Select an external JSON at build time
with `SIMPLER_WSE_CONFIG_FILE`. Use an isolated build and library directory.
The [profile builder](../build_profile.py) records the selected configuration
and binary hashes in `profile.json` and probes the last valid and first invalid
Core IDs. For example, from the repository root run

```bash
python -m tests.st.wse.build_profile \
  --config /path/to/hardware.json --build-root /tmp/wse-test-profile
```

Shared-domain tests derive four 30-Core Devices in one GM domain from the
standard profile and write the test configuration into their temporary build
directory. The [profile tests](../host_build_graph/test_hardware_profile.py)
exercise that setup and a 144-Core external configuration.

```bash
python -m pytest tests/st/wse/host_build_graph/test_hardware_profile.py \
  --platform wsesim --device 0 --max-parallel 1 --manual include --require-pto-isa
```
