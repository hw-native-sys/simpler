# Python Callable Serialization for L3+ Register

On a declared Worker tree, `Worker.register` uses this serialized Python
payload for SubWorker programs. Child schedulers use a `PYTHON_IMPORT`
descriptor on both Local Mailbox and Direct MPI.
An orchestration registered only for the root runs in the application
process and can capture live objects without serializing them. See the
[root execution contract](callable-identity-registration.md#running-a-registered-program-at-the-root).

Registration returns a `CallableHandle`. Task frames carry the handle hash
digest, and integer execution slots remain target-local internals.

## Payload Envelope

Python callable registration uses a small binary envelope followed by the
serializer bytes:

```text
SPYC payload:
  magic: b"SPYC"
  version: uint8 = 1
  serializer: uint8 = 1  # CLOUDPICKLE
  flags: uint16 = 0
  payload_size: uint64
  payload: bytes
```

The `payload` field is `cloudpickle.dumps(target)`.

Targets validate the envelope before unpickling:

- magic must be `SPYC`;
- version must be supported;
- serializer must be `CLOUDPICKLE`;
- flags must be zero;
- `payload_size` must fit within the staged bytes.

This feature unpickles code/data produced by the same user process. It is not
a security boundary and must not be used for untrusted bytes.

## Hashid Descriptor

`PYTHON_SERIALIZED` callable identity is computed from the serialized payload
identity, not from a semantic Python source-code identity:

```text
PYTHON_SERIALIZED descriptor:
  descriptor_schema_version
  callable_kind = PYTHON_SERIALIZED
  payload_format_version
  serializer_id
  payload_sha256
```

`payload_sha256` is computed over the serializer bytes inside the `SPYC`
envelope, not over the header itself.

Equivalent Python functions may produce different cloudpickle bytes and
therefore different hashids. This is expected: the handle identifies the exact
serialized callable payload registered on that Worker.

## Registration Flow

The root serializes the Python function into an `SPYC` payload, computes the
descriptor digest and records one acquisition for the selected targets.
Programs registered before `init()` are installed after the child endpoints
are ready. Live registration waits for all selected targets to acknowledge
installation before returning a handle.

Each scheduler forwards the program only along selected paths. For a local
SubWorker it stages the payload in POSIX shared memory. For a Direct MPI
SubWorker it sends the payload through MPI control. The receiver checks
the payload envelope and the descriptor digest, rejects a mismatch and
installs the callable in a private local slot. Repeated acquisitions share
the installed program until the last reference is released.

## Unregister

Unregister is digest-owned. A child decrements the target-local refcount for
the digest and removes the local mapping only when the final reference is
released. The parent does not send or reuse child slot numbers.

If post-start register fails after a partial install, the parent sends
best-effort digest-owned cleanup. If cleanup cannot be confirmed, that hashid
is marked uncertain on the Worker and later attempts to register the same
hashid are rejected until the Worker is restarted.

## Supported Targets

SubWorkers run serialized callables through `orch.submit_sub`. Child
schedulers import their orchestration by module and qualified name. The
application registers programs for each subtree and passes the required
handles with `TaskArgs.add_handle()`.
