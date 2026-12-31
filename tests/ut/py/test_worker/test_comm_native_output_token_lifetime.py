import os
import selectors
import struct
import subprocess
import sys
import tempfile
import time
from pathlib import Path


HARNESS = Path(__file__).resolve().parents[3] / "vmm_stub"

CHILD = """
import ctypes
import sys

library = ctypes.CDLL(None)
def bind(name, arguments, result=ctypes.c_int):
    function = getattr(library, name)
    function.argtypes = arguments
    function.restype = result
    return function

pointer = ctypes.c_void_p
checkpoint = bind('vmm_stub_checkpoint_init', [ctypes.c_int, ctypes.c_int], None)
expect = bind('vmm_stub_expect', [ctypes.c_uint64, ctypes.c_int, ctypes.c_size_t], None)
set_device = bind('aclrtSetDevice', [ctypes.c_int])
import_handle = bind('aclrtMemImportFromShareableHandle', [ctypes.c_uint64, ctypes.c_int32, ctypes.POINTER(pointer)])
reserve = bind('aclrtReserveMemAddress', [ctypes.POINTER(pointer), ctypes.c_size_t, ctypes.c_size_t, pointer, ctypes.c_uint64])
release = bind('aclrtReleaseMemAddress', [pointer])
free = bind('aclrtFreePhysical', [pointer])
checkpoint(1, int(sys.argv[1]))
assert set_device(3) == 0
resources = []
for descriptor in map(int, sys.argv[2:]):
    expect(descriptor, 3, 8192)
    physical, address = pointer(), pointer()
    assert import_handle(descriptor, 3, ctypes.byref(physical)) == 0
    assert reserve(ctypes.byref(address), 8192, 0, None, 0) == 0
    resources.append((physical, address))
for physical, address in resources:
    assert release(address) == 0
    assert free(physical) == 0
"""


def test_release_checkpoint_keeps_acquisition_token_after_distinct_import():
    selected = HARNESS / ".build/normal/libascendcl.so"
    assert selected.is_file()
    with tempfile.TemporaryFile() as first, tempfile.TemporaryFile() as second, tempfile.TemporaryFile() as errors:
        for backing in (first, second):
            backing.truncate(8192)
        tokens = (first.fileno(), second.fileno())
        acknowledgement_read, acknowledgement_write = os.pipe()
        environment = dict(os.environ)
        environment["LD_PRELOAD"] = str(selected.resolve())
        environment["LD_LIBRARY_PATH"] = str(selected.parent.resolve())
        process = None
        try:
            process = subprocess.Popen([sys.executable, "-c", CHILD, str(acknowledgement_read), *map(str, tokens)],
                                       env=environment, pass_fds=(*tokens, acknowledgement_read),
                                       stdout=subprocess.PIPE, stderr=errors, bufsize=0)
            os.close(acknowledgement_read)
            acknowledgement_read = None
            packets = []
            buffered = b""
            deadline = time.monotonic() + 20
            with selectors.DefaultSelector() as selector:
                selector.register(process.stdout, selectors.EVENT_READ)
                while len(packets) < 4:
                    remaining = deadline - time.monotonic()
                    assert remaining > 0 and selector.select(remaining), "checkpoint timeout"
                    chunk = os.read(process.stdout.fileno(), 128)
                    assert chunk, "missing reservation checkpoint"
                    buffered += chunk
                    while len(buffered) >= 32:
                        packet, buffered = buffered[:32], buffered[32:]
                        packets.append(struct.unpack("=4Q", packet))
                        os.write(acknowledgement_write, b"1")
            assert not buffered
            assert process.wait(timeout=10) == 0
            assert not process.stdout.read()
            assert [(phase, size, token) for phase, address, size, token in packets] == [
                (1, 8192, tokens[0]), (1, 8192, tokens[1]),
                (2, 8192, tokens[0]), (2, 8192, tokens[1])]
            assert packets[0][1] != packets[1][1]
            assert packets[0][1] == packets[2][1] and packets[1][1] == packets[3][1]
        finally:
            if process is not None:
                if process.poll() is None:
                    process.kill()
                process.wait(timeout=10)
                process.stdout.close()
            if acknowledgement_read is not None:
                os.close(acknowledgement_read)
            os.close(acknowledgement_write)
