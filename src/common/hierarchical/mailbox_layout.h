/*
 * Copyright (c) PyPTO Contributors.
 * This program is free software, you can redistribute it and/or modify it under the terms and conditions of
 * CANN Open Software License Agreement Version 2.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 * -----------------------------------------------------------------------------------------------------------
 */

#pragma once

#include <algorithm>
#include <cstddef>
#include <cstdint>
#include <type_traits>

#include "common/endpoint_failure_identity.h"
#include "types.h"

// =============================================================================
// Unified mailbox layout (PROCESS mode)
// =============================================================================
//
// NEXT_LEVEL and SUB workers share the frames and run-state table.
// A chip with a larger argument envelope has a separate blob per request
// after the table, covered by the same frame publication and acknowledgement.

enum class MailboxState : int32_t {
    IDLE = 0,
    TASK_READY = 1,
    TASK_DONE = 2,
    SHUTDOWN = 3,
    CONTROL_REQUEST = 4,
    CONTROL_DONE = 5,
    // Startup readiness handshake, driven entirely by the Python facade
    // (_await_children_ready). A child writes INIT_READY after its expensive
    // init (ChipWorker::init / inner Worker::init) succeeds, or INIT_FAILED
    // after it fails. The parent barrier waits for EVERY child to reach
    // INIT_READY before any dispatch (CTRL_PREPARE or TASK_READY) goes out,
    // which also aligns the host-side stream-sync windows across distributed
    // ranks so cross-rank init skew never charges against the per-rank
    // PLATFORM_STREAM_SYNC_TIMEOUT_MS budget (issue #897).
    INIT_READY = 6,
    INIT_FAILED = 7,
    FRAME_STAGED = 8,
    TASK_LAUNCHED = 9,
    TASK_FAILED = 10,
    ACTIVATE = 11,
    PREPARE_READY = 12,
    TASK_ENDED = 13,
    CANCEL_STAGED = 15,
};

enum class MailboxPreparationDisposition : int32_t {
    NONE = 0,
    VALIDATED_ONLY = 1,
    NATIVE_PREPARED = 2,
};

bool mailbox_compare_exchange_state(char *frame, MailboxState expected, MailboxState desired) noexcept;

// The default chip argument envelope fits entirely in a request frame.
static constexpr size_t MAILBOX_FRAME_SIZE = 65536;
static constexpr size_t MAILBOX_CONTROL_FRAME = 0;
static constexpr size_t MAILBOX_FIRST_TASK_FRAME = 1;

// Error message region. 256 B of headroom is enough for
// `<ExceptionType>: <short message>` produced by the child-side Python loops;
// anything longer is truncated + NUL-terminated.
static constexpr size_t MAILBOX_ERROR_MSG_SIZE = 256;
// A collective release may be retried once every participant has retired its uses.
static constexpr int32_t MAILBOX_ERROR_DEFERRED = 2;
// A failed native run without last-use proof retains its resources until teardown.
static constexpr int32_t MAILBOX_ERROR_EXECUTION_UNCONFIRMED = 3;

/**
 * Request frames: how many payload hand-offs may be outstanding at once.
 *
 * A request frame carries one submission's bytes — callable digest, config,
 * lease and the args blob — and nothing about the run's life. The child copies
 * the blob out and says so, and the frame is immediately reusable by the next
 * submission while the run it carried is still executing. So this bounds
 * *concurrent hand-off*, not concurrent runs, and two is enough to keep one
 * hand-off in flight while the next is written.
 */
static constexpr size_t MAILBOX_REQUEST_FRAMES = 2;

/**
 * Run-state entries beyond the granted sets.
 *
 * `M = granted + K`. The extra `K` is what lets a request be handed over before
 * a set is free: the entry exists from the moment the parent publishes, and the
 * run it names waits for a set without holding a 64 KiB frame to do it.
 */
constexpr size_t mailbox_run_entry_count(size_t granted_sets) { return granted_sets + MAILBOX_REQUEST_FRAMES; }

/**
 * One run's whole cross-process state, for its whole life.
 *
 * Separate from the request frame that delivered it, which is the point: a
 * 64 KiB frame is held only for the hand-off, and this small entry is held for
 * the run. POD and contiguous — it is written by a parent and read by its forked
 * child, so it carries no pointer and no C++ type with a vtable or an allocator.
 *
 * The parent initializes the result for each generation before publishing
 * the request frame. The child may overwrite it until the terminal release
 * store, its final entry access. The parent acquires that state and reads
 * the result before recycling the entry.
 */
struct MailboxRunEntry {
    /* Parent sets IDLE and may CAS FRAME_STAGED to ACTIVATE or CANCEL_STAGED.
       The child publishes the terminal state. */
    int32_t state;
    /* Parent initializes zero. The chip child replaces the result pair on error or nonempty text. */
    int32_t error;
    /* Device, at the kernel-launch marker. Sticky; the parent clears it on allocate. */
    int32_t accepted;
    /* Child, before the terminal state. */
    int32_t preparation_disposition;
    /* Parent, on allocate and free. Odd while in use, even while free; a stale
       reference carrying an older value is refused rather than acted on. */
    uint64_t entry_generation;
    /* Child, once, after copying the args blob out of its request frame. A
       level, not a pulse: the parent compares it with the generation of the
       frame it published, so a missed observation is impossible. */
    uint64_t frame_consumed_generation;
    /* Parent, before publishing; the identity the child checks its frame against. */
    uint64_t run_id;
    uint64_t slot_id;
    uint64_t generation;
    uint64_t dispatch_id;
    uint64_t task_slot;
    uint64_t group_index;
    uint64_t group_size;
    /* Parent initializes an empty string. Child text is NUL-terminated and truncated to fit. */
    char error_text[MAILBOX_ERROR_MSG_SIZE];
    /* Run-resource sets the child reports it can hold. Published atomically
       before physical END and semantic terminal; END leaves the entry owned
       by the child, so the parent reads an atomic snapshot. A count of
       identities, never bytes; zero means "no report". */
    uint32_t admissible_run_resource_sets;
    /* Parent, identity-checked while occupied; child acquire-loads in its
       existing mailbox loop. A level request, not an activation or verdict. */
    int32_t observation_requested;
    /* Parent, identity-checked while occupied. Read by the child's native wait. */
    int32_t peer_cancel_requested;
    /* Parent, identity-checked: no earlier dispatch can still arrive. This
       permits native preparation only; activation has its own protocol. */
    int32_t prepare_ordered;
    /* Per generation the parent grants held enqueue after resource sealing
       (0 -> 1). The child acknowledges successful device submission (1 -> 2).
       Both nonzero values preserve the grant until the entry is retired. */
    int32_t enqueue_before_success;
    /* Parent publishes the byte offset of this rank's input lease, or -1. */
    int32_t input_pack_offset;
    /* Parent clears on reuse. Before publishing the terminal state, the
       child may report an endpoint failure on its own device. Zero magic
       means no identity. These fields are separate from error_text. */
    uint32_t endpoint_identity_magic;
    uint32_t endpoint_kind;
    uint32_t endpoint_op;
    uint32_t endpoint_device_id;
    uint64_t endpoint_provider_resource_id;
};
static_assert(
    std::is_trivially_copyable_v<MailboxRunEntry> && std::is_standard_layout_v<MailboxRunEntry>,
    "a run-state entry crosses a process boundary, so it must be POD and position-independent"
);
static_assert(
    offsetof(MailboxRunEntry, endpoint_identity_magic) >=
        offsetof(MailboxRunEntry, input_pack_offset) + sizeof(int32_t),
    "endpoint identity must be appended after the existing entry fields"
);
static_assert(
    sizeof(MailboxRunEntry) == offsetof(MailboxRunEntry, endpoint_provider_resource_id) + sizeof(uint64_t),
    "endpoint identity tail padding"
);

inline MailboxEndpointIdentity read_mailbox_endpoint_identity(const MailboxRunEntry &entry) noexcept {
    if (entry.endpoint_identity_magic != kEndpointFailureIdentityMagic ||
        !endpoint_failure_kind_known(entry.endpoint_kind) || !endpoint_failure_op_known(entry.endpoint_op)) {
        return {};
    }
    return {
        entry.endpoint_identity_magic, entry.endpoint_kind, entry.endpoint_op, entry.endpoint_device_id,
        entry.endpoint_provider_resource_id
    };
}

inline void clear_mailbox_endpoint_identity(MailboxRunEntry &entry) noexcept {
    entry.endpoint_identity_magic = 0;
    entry.endpoint_kind = 0;
    entry.endpoint_op = 0;
    entry.endpoint_device_id = 0;
    entry.endpoint_provider_resource_id = 0;
}

// The parent owns the entry until publication. Generation and handshake
// words are published separately with release ordering.
inline void reset_mailbox_run_status(MailboxRunEntry &entry) noexcept {
    entry.error = 0;
    entry.observation_requested = 0;
    entry.peer_cancel_requested = 0;
    entry.admissible_run_resource_sets = 0;
    entry.prepare_ordered = 0;
    entry.enqueue_before_success = 0;
    entry.preparation_disposition = static_cast<int32_t>(MailboxPreparationDisposition::NONE);
    std::fill_n(entry.error_text, sizeof(entry.error_text), '\0');
    clear_mailbox_endpoint_identity(entry);
}

// This layout carries no version field, and `validate_mailbox_region` checks a
// mapping against the `sizeof` of the process doing the checking — so both ends
// of a version-skewed pair accept their own mapping and then disagree about
// where a field starts. Parent and child are the same build here, which is what
// makes that safe; a deployment that could pair different builds needs a
// negotiated version before this struct grows again.

/** Stride between entries. Rounded up so every entry keeps 8-byte field alignment. */
static constexpr size_t MAILBOX_RUN_ENTRY_ALIGNMENT = 64;
static constexpr size_t MAILBOX_RUN_ENTRY_STRIDE =
    (sizeof(MailboxRunEntry) + MAILBOX_RUN_ENTRY_ALIGNMENT - 1) & ~(MAILBOX_RUN_ENTRY_ALIGNMENT - 1);

/** Byte offset of the entry table, which follows the control and request frames. */
static constexpr size_t MAILBOX_RUN_ENTRY_TABLE_OFFSET = MAILBOX_FRAME_SIZE * (1 + MAILBOX_REQUEST_FRAMES);

/**
 * Base mailbox bytes for `granted_sets` in-flight runs, before any separate blobs.
 *
 * One control frame, `MAILBOX_REQUEST_FRAMES` request frames, and one run-state
 * entry per run the endpoint may hold plus the hand-offs in flight. Only the
 * entry table grows with the grant, so a deeper context costs 448 B per run
 * rather than 64 KiB. The Python facade that creates the shared-memory region
 * reads this through the same binding, so both ends derive the size from one
 * place.
 */
constexpr size_t mailbox_size(size_t granted_sets) {
    return MAILBOX_RUN_ENTRY_TABLE_OFFSET + MAILBOX_RUN_ENTRY_STRIDE * mailbox_run_entry_count(granted_sets);
}

/**
 * The largest grant a mailbox may be sized for: a 1 TiB entry table.
 *
 * Larger grants are rejected by this conservative sizing policy; their computed
 * size is still representable in a 64-bit `size_t`. The Python binding has
 * applied the same cap since the grant became caller-chosen.
 */
static constexpr uint64_t MAILBOX_MAX_GRANTED_SETS =
    (static_cast<uint64_t>(1) << 40) / static_cast<uint64_t>(MAILBOX_RUN_ENTRY_STRIDE);

/**
 * Base region bytes for `granted_sets`, or 0 when it is outside the admitted range.
 *
 * Zero is never a mailbox's size — even the smallest grant has the frames — so
 * it carries the refusal with no second out-parameter. Whoever maps a region and
 * whoever validates one both ask this, which is what keeps the bound they
 * enforce the same bound.
 */
constexpr size_t mailbox_size_for_grant(uint64_t granted_sets) {
    if (granted_sets == 0 || granted_sets > MAILBOX_MAX_GRANTED_SETS) return 0;
    return mailbox_size(static_cast<size_t>(granted_sets));
}

/** Run-state entry `index` inside a mapped mailbox region. */
inline MailboxRunEntry *mailbox_run_entry(void *mailbox, size_t index) {
    return reinterpret_cast<MailboxRunEntry *>(
        static_cast<char *>(mailbox) + MAILBOX_RUN_ENTRY_TABLE_OFFSET + MAILBOX_RUN_ENTRY_STRIDE * index
    );
}

/**
 * Run-resource sets a mailbox is built for when whoever creates it does not say.
 *
 * Not a ceiling — nothing refuses a larger region, and the endpoint's counts
 * come from its worker's grant. This is the convenience size for a caller with
 * no grant to size from, which in practice is a fixture standing in for the
 * Python facade.
 */
static constexpr size_t MAILBOX_DEFAULT_GRANTED_SETS = 3;
static constexpr size_t MAILBOX_SIZE = mailbox_size(MAILBOX_DEFAULT_GRANTED_SETS);

// CallConfig is written/read as a single packed POD block (see call_config.h).
// Both ends transfer it with one memcpy — no per-field offsets to keep in sync.
//
// The generation-safe run lease follows CallConfig. MAILBOX_OFF_ARGS is
// derived by rounding up the lease's end so the
// args blob's first ChipTensor field (buffer.addr, a uint64_t at OFF_ARGS+8) is
// 8-byte aligned, avoiding SIGBUS on strict-alignment platforms (aarch64
// atomics, some ARM cores). The base frame carries control commands; task
// frames use the same relative layout without sharing those bytes.
static constexpr ptrdiff_t MAILBOX_OFF_STATE = 0;
static constexpr ptrdiff_t MAILBOX_OFF_ERROR = 4;
static constexpr ptrdiff_t MAILBOX_OFF_CALLABLE = 8;  // template bytes, 0 for explicit args, or control command
static constexpr ptrdiff_t MAILBOX_OFF_CONFIG = 16;
static constexpr ptrdiff_t MAILBOX_OFF_PIPELINE_LEASE =
    (MAILBOX_OFF_CONFIG + static_cast<ptrdiff_t>(sizeof(CallConfig)) + 7) & ~ptrdiff_t{7};
static constexpr ptrdiff_t MAILBOX_OFF_ARGS =
    (MAILBOX_OFF_PIPELINE_LEASE + static_cast<ptrdiff_t>(sizeof(PipelineSlotLease)) + 7) & ~ptrdiff_t{7};
static_assert(MAILBOX_OFF_ARGS % 8 == 0, "MAILBOX_OFF_ARGS must be 8-aligned for ChipTensor.buffer.addr");
static_assert(
    MAILBOX_OFF_CONFIG + static_cast<ptrdiff_t>(sizeof(CallConfig)) <= MAILBOX_OFF_ARGS,
    "CallConfig overflows reserved config region"
);
static_assert(
    MAILBOX_OFF_PIPELINE_LEASE + static_cast<ptrdiff_t>(sizeof(PipelineSlotLease)) <= MAILBOX_OFF_ARGS,
    "PipelineSlotLease overflows reserved lease region"
);
static constexpr ptrdiff_t MAILBOX_OFF_ERROR_MSG =
    static_cast<ptrdiff_t>(MAILBOX_FRAME_SIZE) - static_cast<ptrdiff_t>(MAILBOX_ERROR_MSG_SIZE);
// Launch acceptance is sticky, not a MailboxState: a state word carrying it
// loses the ACK whenever the child reaches TASK_DONE between two parent polls,
// which is exactly the short-task case the fence exists to pipeline. The child
// sets it only after a real native launch; the parent clears it when it
// allocates the entry, so nothing else can overwrite it in between. It lives on
// the run-state entry rather than the request frame because the device writes it
// after the frame has already been handed back.
static constexpr int32_t MAILBOX_TASK_ACCEPTED = 1;
// A request frame's own header, in the bytes the identity trailer used to hold:
// which entry this payload belongs to, that entry's generation, and this
// frame's own generation — which the child echoes to say the blob is copied.
static constexpr ptrdiff_t MAILBOX_OFF_FRAME_ENTRY_INDEX = MAILBOX_OFF_ERROR_MSG - 32;
static constexpr ptrdiff_t MAILBOX_OFF_FRAME_ENTRY_GENERATION = MAILBOX_OFF_ERROR_MSG - 24;
static constexpr ptrdiff_t MAILBOX_OFF_FRAME_GENERATION = MAILBOX_OFF_ERROR_MSG - 16;
// Termination is a sticky one-way word on the control frame, not a MailboxState:
// MAILBOX_OFF_STATE has three writers (the parent's CONTROL_REQUEST, the child's
// CONTROL_DONE, and this endpoint's return-to-IDLE), any of which overwrites a
// SHUTDOWN store. Only a terminating parent writes this word, 0 -> 1, and
// nothing ever clears it, so a child that observes it exits its serve loop no
// matter what state word a concurrent control command leaves behind.
static constexpr ptrdiff_t MAILBOX_OFF_SHUTDOWN = MAILBOX_OFF_ERROR_MSG - 80;
static constexpr int32_t MAILBOX_SHUTDOWN_REQUESTED = 1;
// Python reserves the preceding 32-bit word (MAILBOX_OFF_SHUTDOWN - 4) for
// the parent to publish that all CCU peers have stopped.
// The chip child's teardown observation, published once on the control frame
// after its device teardown returns. Reserved on every frame for the same
// reason the shutdown word is: a task-args blob must not be able to reach it.
//
// It is a record rather than a state word because its fields are only
// meaningful together, and `schema` at offset 0 is what makes that safe: the
// producer fills the payload first and releases `schema` last, so a reader
// that acquire-loads TEARDOWN_REPORT_SCHEMA has the whole record and a reader
// that finds anything else has none of it.
static constexpr ptrdiff_t MAILBOX_OFF_TEARDOWN_REPORT =
    MAILBOX_OFF_SHUTDOWN - static_cast<ptrdiff_t>(SIMPLER_TEARDOWN_REPORT_BYTES) - 8;
static constexpr ptrdiff_t MAILBOX_OFF_TEARDOWN_REPORT_SCHEMA = MAILBOX_OFF_TEARDOWN_REPORT;

// Provider-store sweep record on the control frame, immediately before the
// teardown record. Reserved on every frame so a task-args blob cannot reach
// it. `schema` is the last field of the header and the last word stored, with
// release semantics: a reader that acquire-loads SWEEP_REPORT_SCHEMA has the
// whole record, and any other value means there is no record. There is no
// generation field. A count above capacity is not a record: the producer
// leaves `schema` unset rather than publishing a prefix.
static constexpr uint32_t SWEEP_REPORT_MAGIC = 0x53575231u;
static constexpr uint32_t SWEEP_REPORT_SCHEMA = 1u;
static constexpr uint32_t SWEEP_PART_NOT_RUN = 0u;
static constexpr uint32_t SWEEP_PART_RELEASED = 1u;
static constexpr uint32_t SWEEP_PART_FAILED = 2u;
static constexpr size_t MAILBOX_SWEEP_REPORT_CAPACITY = 64;

struct SweepReportHeader {
    uint32_t magic;
    uint32_t count;
    uint32_t capacity;
    uint32_t schema;
};

struct SweepReportEntry {
    uint64_t provider_resource_id;
    uint32_t payload_outcome;
    uint32_t counter_outcome;
};

static_assert(std::is_standard_layout_v<SweepReportHeader> && std::is_trivially_copyable_v<SweepReportHeader>);
static_assert(std::is_standard_layout_v<SweepReportEntry> && std::is_trivially_copyable_v<SweepReportEntry>);
static_assert(sizeof(SweepReportHeader) == 16, "sweep report header is 16 bytes");
static_assert(sizeof(SweepReportEntry) == 16, "sweep report entry is 16 bytes");
static_assert(offsetof(SweepReportHeader, schema) == sizeof(SweepReportHeader) - sizeof(uint32_t));
static constexpr size_t MAILBOX_SWEEP_REPORT_BYTES =
    sizeof(SweepReportHeader) + MAILBOX_SWEEP_REPORT_CAPACITY * sizeof(SweepReportEntry);
static constexpr ptrdiff_t MAILBOX_OFF_SWEEP_REPORT =
    MAILBOX_OFF_TEARDOWN_REPORT - static_cast<ptrdiff_t>(MAILBOX_SWEEP_REPORT_BYTES);
static constexpr ptrdiff_t MAILBOX_OFF_SWEEP_REPORT_SCHEMA =
    MAILBOX_OFF_SWEEP_REPORT + static_cast<ptrdiff_t>(offsetof(SweepReportHeader, schema));

static constexpr ptrdiff_t MAILBOX_OFF_TASK_CALLABLE_HASH = MAILBOX_OFF_ARGS;
static constexpr ptrdiff_t MAILBOX_OFF_TASK_ARGS_BLOB =
    MAILBOX_OFF_TASK_CALLABLE_HASH + static_cast<ptrdiff_t>(CALLABLE_HASH_DIGEST_SIZE);
static constexpr size_t CTRL_SHM_NAME_BYTES = 32;
static constexpr ptrdiff_t MAILBOX_OFF_CONTROL_CALLABLE_HASH =
    MAILBOX_OFF_ARGS + static_cast<ptrdiff_t>(CTRL_SHM_NAME_BYTES);
static_assert(
    MAILBOX_OFF_TASK_ARGS_BLOB < MAILBOX_OFF_SWEEP_REPORT,
    "mailbox task-args region must precede the sweep record, the teardown record, the shutdown "
    "word and the frame protocol trailer"
);
static_assert(
    MAILBOX_OFF_TEARDOWN_REPORT % 8 == 0,
    "the teardown record starts 8-aligned so its schema word is atomically storable"
);
static_assert(
    MAILBOX_OFF_SWEEP_REPORT % alignof(SweepReportEntry) == 0,
    "the sweep record starts 8-aligned so its schema word is atomically storable"
);
static_assert(
    MAILBOX_OFF_SWEEP_REPORT + static_cast<ptrdiff_t>(MAILBOX_SWEEP_REPORT_BYTES) == MAILBOX_OFF_TEARDOWN_REPORT,
    "the sweep record runs from its offset up to the teardown record and does not pass it"
);
static_assert(
    MAILBOX_OFF_SWEEP_REPORT + static_cast<ptrdiff_t>(MAILBOX_SWEEP_REPORT_BYTES) <=
        static_cast<ptrdiff_t>(MAILBOX_FRAME_SIZE),
    "the sweep record stays inside the frame"
);
static_assert(MAILBOX_OFF_SWEEP_REPORT == 64112, "sweep report offset");
static_assert(MAILBOX_SWEEP_REPORT_BYTES == 1040, "sweep report is 1040 bytes");
static_assert(MAILBOX_OFF_TEARDOWN_REPORT == 65152, "teardown record offset");
static_assert(MAILBOX_OFF_TASK_ARGS_BLOB == 1120, "task-args blob offset");
// The sweep record, the teardown record and the shutdown word are reserved on
// every frame, not just the control frame, so the args region a task frame
// accepts can never reach them. Only the control frame publishes a sweep record.
static constexpr size_t MAILBOX_ARGS_CAPACITY =
    static_cast<size_t>(MAILBOX_OFF_SWEEP_REPORT) - static_cast<size_t>(MAILBOX_OFF_TASK_ARGS_BLOB);
static_assert(MAILBOX_ARGS_CAPACITY == 62992, "args capacity after the sweep reservation");
// Each mailbox slot carries a wire Tensor up to the point of chip materialization.
constexpr size_t mailbox_member_bytes(size_t tensors, size_t scalars) {
    return TASK_ARGS_BLOB_HEADER_SIZE + tensors * sizeof(Tensor) + scalars * sizeof(uint64_t);
}
static_assert(
    MAILBOX_ARGS_CAPACITY >= mailbox_member_bytes(CHIP_MAX_TENSOR_ARGS, CHIP_MAX_SCALAR_ARGS),
    "an inline mailbox must hold the default chip argument envelope"
);

struct MailboxLayout {
    uint32_t args_capacity{MAILBOX_ARGS_CAPACITY};

    // The blob codec addresses each scalar section as a uint64_t array.
    constexpr size_t separate_stride() const {
        if (args_capacity <= MAILBOX_ARGS_CAPACITY) return 0;
        return (static_cast<size_t>(args_capacity) + 7) & ~size_t{7};
    }

    constexpr size_t size_for_grant(uint64_t granted_sets) const {
        const size_t base = mailbox_size_for_grant(granted_sets);
        return base == 0 ? 0 : base + MAILBOX_REQUEST_FRAMES * separate_stride();
    }

    // Both peers use the child grant, even when the parent reserved a larger
    // region. Each request owns its blob until the child echoes its generation.
    constexpr size_t args_offset(size_t granted_sets, size_t frame_index) const {
        if (args_capacity <= MAILBOX_ARGS_CAPACITY)
            return (MAILBOX_FIRST_TASK_FRAME + frame_index) * MAILBOX_FRAME_SIZE + MAILBOX_OFF_TASK_ARGS_BLOB;
        return mailbox_size(granted_sets) + frame_index * separate_stride();
    }
};
