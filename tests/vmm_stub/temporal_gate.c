#define _GNU_SOURCE
#include <dlfcn.h>
#include <errno.h>
#include <poll.h>
#include <pthread.h>
#include <stdatomic.h>
#include <stdint.h>
#include <stdlib.h>
#include <sys/syscall.h>
#include <unistd.h>

static pthread_mutex_t trace_lock = PTHREAD_MUTEX_INITIALIZER;
static uint64_t sequence;
static int trace_fd = -1;
static int acknowledgement_fd = -1;
static int release_fd = -1;
static _Thread_local uint64_t operation;
static atomic_int gate_state;
static atomic_int armed;
static uintptr_t target_address;
static uintptr_t host_address;
static size_t target_count;
static int target_kind;
static int boundary;

void *vmm_temporal_delegate(const char *name) {
    void *address = dlsym(RTLD_NEXT, name);
    if (!address) _exit(120);
    return address;
}

void vmm_temporal_init(int trace, int acknowledgement, int release) {
    trace_fd = trace;
    acknowledgement_fd = acknowledgement;
    release_fd = release;
}

void vmm_temporal_operation(uint64_t identity) { operation = identity; }
int vmm_temporal_state(void) { return atomic_load_explicit(&gate_state, memory_order_acquire); }

void vmm_temporal_arm(uintptr_t address, uintptr_t host, size_t count, int kind, int phase) {
    target_address = address;
    host_address = host;
    target_count = count;
    target_kind = kind;
    boundary = phase;
    atomic_store(&gate_state, 0);
    atomic_store_explicit(&armed, phase != 0, memory_order_release);
}

static void emit(uint64_t op, int result, uintptr_t address, size_t bytes,
                 uintptr_t physical, uint64_t token, uintptr_t host, int kind, size_t capacity) {
    if (trace_fd < 0) return;
    pthread_mutex_lock(&trace_lock);
    uint64_t packet[16] = {0x564d4d54494d45, 1, (uint64_t)getpid(), ++sequence, 1,
        operation, (uint64_t)syscall(SYS_gettid), op, (uint64_t)(int64_t)result,
        address, bytes, physical, token, host, (uint64_t)kind, capacity};
    size_t pending = sizeof(packet);
    const char *cursor = (const char *)packet;
    while (pending) {
        ssize_t written = write(trace_fd, cursor, pending);
        if (written < 0 && errno == EINTR) continue;
        if (written <= 0) _exit(121);
        cursor += written;
        pending -= (size_t)written;
    }
    pthread_mutex_unlock(&trace_lock);
}

static void park(uintptr_t address, uintptr_t host, size_t count, int kind, size_t capacity) {
    emit(8, 0, address, count, 0, 0, host, kind, capacity);
    atomic_store_explicit(&gate_state, 1, memory_order_release);
    if (write(acknowledgement_fd, "E", 1) != 1) _exit(122);
    struct pollfd waiting = {.fd = release_fd, .events = POLLIN};
    int ready;
    do { ready = poll(&waiting, 1, 30000); } while (ready < 0 && errno == EINTR);
    char acknowledgement;
    if (ready != 1 || read(release_fd, &acknowledgement, 1) != 1 || acknowledgement != 'R') _exit(123);
    emit(9, 0, address, count, 0, 0, host, kind, capacity);
    atomic_store_explicit(&gate_state, 2, memory_order_release);
    if (write(acknowledgement_fd, "R", 1) != 1) _exit(124);
}

int aclrtMemcpy(void *destination, size_t capacity, const void *source, size_t count, int kind) {
    int (*delegate)(void *, size_t, const void *, size_t, int) = vmm_temporal_delegate("aclrtMemcpy");
    uintptr_t address = (uintptr_t)(kind == 1 ? destination : source);
    uintptr_t host = (uintptr_t)(kind == 1 ? source : destination);
    int selected = atomic_load_explicit(&armed, memory_order_acquire) && operation == 100 &&
        address == target_address && host == host_address && count == target_count &&
        kind == target_kind && capacity == count;
    if (selected) selected = atomic_exchange(&armed, 0);
    if (selected && boundary == 1) park(address, host, count, kind, capacity);
    int result = delegate(destination, capacity, source, count, kind);
    if (selected && boundary == 2 && result == 0) park(address, host, count, kind, capacity);
    emit(7, result, address, count, 0, 0, host, kind, capacity);
    return result;
}

int aclrtMemImportFromShareableHandle(uint64_t token, int32_t device, void **physical) {
    int (*delegate)(uint64_t, int32_t, void **) = vmm_temporal_delegate("aclrtMemImportFromShareableHandle");
    int result = delegate(token, device, physical);
    emit(1, result, 0, 0, physical ? (uintptr_t)*physical : 0, token, 0, device, 0);
    return result;
}

int aclrtReserveMemAddress(void **address, size_t bytes, size_t alignment, void *requested, uint64_t flags) {
    int (*delegate)(void **, size_t, size_t, void *, uint64_t) = vmm_temporal_delegate("aclrtReserveMemAddress");
    int result = delegate(address, bytes, alignment, requested, flags);
    emit(2, result, address ? (uintptr_t)*address : 0, bytes, 0, 0, 0, 0, 0);
    return result;
}

int aclrtMapMem(void *address, size_t bytes, size_t offset, void *physical, uint64_t flags) {
    int (*delegate)(void *, size_t, size_t, void *, uint64_t) = vmm_temporal_delegate("aclrtMapMem");
    int result = delegate(address, bytes, offset, physical, flags);
    emit(3, result, (uintptr_t)address, bytes, (uintptr_t)physical, 0, 0, 0, 0);
    return result;
}

int aclrtUnmapMem(void *address) {
    int (*delegate)(void *) = vmm_temporal_delegate("aclrtUnmapMem");
    emit(10, 0, (uintptr_t)address, 0, 0, 0, 0, 0, 0);
    int result = delegate(address);
    emit(4, result, (uintptr_t)address, 0, 0, 0, 0, 0, 0);
    return result;
}

int aclrtReleaseMemAddress(void *address) {
    int (*delegate)(void *) = vmm_temporal_delegate("aclrtReleaseMemAddress");
    int result = delegate(address);
    emit(5, result, (uintptr_t)address, 0, 0, 0, 0, 0, 0);
    return result;
}

int aclrtFreePhysical(void *physical) {
    int (*delegate)(void *) = vmm_temporal_delegate("aclrtFreePhysical");
    int result = delegate(physical);
    emit(6, result, 0, 0, (uintptr_t)physical, 0, 0, 0, 0);
    return result;
}
