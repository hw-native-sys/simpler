# A3 IN_DIE RDMA through the direct SDK

This example compiles the shared PUT/GET templates, registers ordinary
`ChipCallable` objects, and uses one retained DEVICE domain for four runs.
The operation, offsets, byte count and QP index change between requests. Sources
are staged on both ranks before submission; readback starts only after `run()`
has joined the AIV FIN and the real CQ completion on both devices.

Requirements: Linux, CANN with A3 support, HCCP/verbs headers, `libra` and two A3
devices with configured RoCE IPs. `a2a3sim` cannot validate the IN_DIE data path.
Pytest excludes this two-device example by default. To run it on a configured
pair, select this directory with `--platform a2a3 --device 0,1 --manual only`,
or use the standalone command below to pass explicit RoCE addresses.
Build the runtime and the kernels with the same `pto_isa.pin`. A3 onboard
builds always compile the RDMA provider; domains explicitly request its resources.
The Host domain code uses the
normal C++ build and `PTO_NPU_ARCH_A2A3` workspace declarations. It does not
require a translation-unit CCEC compilation special case.
Use `PTO_HCCP_INCLUDE_DIR` for the SDK's HCCP network header directory when those
headers are distributed separately. Standard CMake include prefixes may locate
the verbs and HCCL development headers.

```bash
source /path/to/ascend-toolkit/set_env.sh
python -m pip install --no-build-isolation --config-settings=build.targets=build_package_a2a3 .
python examples/a2a3/tensormap_and_ringbuffer/rdma_async_completion_demo/test_rdma_async_completion_demo.py \
    --devices 0 1 --roce-ips 192.0.2.1 192.0.2.2
```

Replace the documentation addresses with the **device RoCE** addresses, in
domain member order. Omit `--roce-ips` only when PTO can discover one unambiguous
device address. Host Ethernet addresses are not substitutes. `RdmaConfig`
contains domain resources; each submission still passes six fresh uint64 values.
Offsets and byte counts must be multiples of 64; transfers must be nonempty
and no larger than `INT32_MAX` bytes under this backend's initial contract.
The private example compiler helper creates no communicator, MR or QP and is
not an additional public SDK factory.

On hosts with Docker bridges or multiple interfaces, set the existing HCCL
`HCCL_SOCKET_IFNAME` variable to an active Host interface for communicator
bootstrap. This selects the control network; payloads still use the device RoCE
addresses. The declared `window` buffer covers all bytes staged by the example.
The Python request is captured by the callback; `Worker.run(args=...)` remains
reserved for ordinary `TaskArgs`.

One AIV invocation emits one transfer. Under the QP producer lock, AIV checks
SQ/CQ capacity and submits; a full queue leaves the request unsubmitted, and the
standalone builtin reports a task error. AICPU alone consumes CQEs: it confirms
owner/status, writes the CQ doorbell for the continuous successful prefix and
advances CQ/SQ tail. AIV never calls CQ progress or event Wait/Test on these QPs.
Remote source stability and permission to overwrite a destination remain
application responsibilities. This example stages both ranks and joins each
phase through the existing Worker run fence.

After producers stop, release checks every local peer/QP before entering the
member barrier. Unconfirmed drain retains the domain's resources; run exit alone
does not prove NIC completion. The Host only reads reclaimed counters through
device-scoped HAL D2H copies; HCCP data-plane addresses are not Host pointers.

Implementation progress, historical smoke results and remaining acceptance are
tracked in [#3311](https://github.com/hw-native-sys/simpler/issues/3311) and
[#3335](https://github.com/hw-native-sys/simpler/issues/3335).
