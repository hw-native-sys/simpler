#define _GNU_SOURCE
#include <dlfcn.h>
#include <errno.h>
#include <fcntl.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <unistd.h>

static int event_output = -1;
static uint64_t event_sequence;
static uint64_t command_epoch;

void *vmm_tap_delegate(const char *name) {
    int saved_errno = errno;
    dlerror();
    void *target = dlsym(RTLD_NEXT, name);
    const char *error = dlerror();
    if (error || !target) {
        fprintf(stderr, "VMM_ABI_TAP_RESOLVE %s: %s\n", name, error ? error : "null symbol");
        abort();
    }
    errno = saved_errno;
    return target;
}

void vmm_tap_init(int descriptor) {
    int saved_errno = errno;
    int flags = fcntl(descriptor, F_GETFL);
    if (flags < 0 || fcntl(descriptor, F_SETFL, flags | O_NONBLOCK) < 0) abort();
    event_output = descriptor;
    event_sequence = 0;
    command_epoch = 0;
    errno = saved_errno;
}

void vmm_tap_epoch(uint64_t epoch) { command_epoch = epoch; }

static void emit(uint64_t operation, int result, uintptr_t address, size_t bytes,
                 uintptr_t physical, uint64_t token, size_t offset, uint64_t flags) {
    if (event_output < 0) return;
    int saved_errno = errno;
    uint64_t packet[13] = {0x564d4d544150, 1, (uint64_t)getpid(), ++event_sequence,
        command_epoch, operation, (uint64_t)(int64_t)result, address, bytes,
        physical, token, offset, flags};
    ssize_t written;
    do { written = write(event_output, packet, sizeof(packet)); } while (written < 0 && errno == EINTR);
    if (written != sizeof(packet)) {
        fputs("VMM_ABI_TAP_CHANNEL\n", stderr);
        abort();
    }
    errno = saved_errno;
}

int aclrtMemImportFromShareableHandle(uint64_t token, int32_t device, void **handle) {
    int (*delegate)(uint64_t, int32_t, void **) = vmm_tap_delegate("aclrtMemImportFromShareableHandle");
    int result = delegate(token, device, handle);
    emit(1, result, 0, 0, result == 0 && handle ? (uintptr_t)*handle : 0, token, 0, (uint64_t)(int64_t)device);
    return result;
}

int aclrtReserveMemAddress(void **address, size_t bytes, size_t alignment, void *requested, uint64_t flags) {
    int (*delegate)(void **, size_t, size_t, void *, uint64_t) = vmm_tap_delegate("aclrtReserveMemAddress");
    int result = delegate(address, bytes, alignment, requested, flags);
    emit(2, result, result == 0 && address ? (uintptr_t)*address : 0, bytes, (uintptr_t)requested, 0, alignment, flags);
    return result;
}

int aclrtMapMem(void *address, size_t bytes, size_t offset, void *physical, uint64_t flags) {
    int (*delegate)(void *, size_t, size_t, void *, uint64_t) = vmm_tap_delegate("aclrtMapMem");
    int result = delegate(address, bytes, offset, physical, flags);
    emit(3, result, (uintptr_t)address, bytes, (uintptr_t)physical, 0, offset, flags);
    return result;
}

int aclrtUnmapMem(void *address) {
    int (*delegate)(void *) = vmm_tap_delegate("aclrtUnmapMem");
    int result = delegate(address);
    emit(4, result, (uintptr_t)address, 0, 0, 0, 0, 0);
    return result;
}

int aclrtReleaseMemAddress(void *address) {
    int (*delegate)(void *) = vmm_tap_delegate("aclrtReleaseMemAddress");
    int result = delegate(address);
    emit(5, result, (uintptr_t)address, 0, 0, 0, 0, 0);
    return result;
}

int aclrtFreePhysical(void *physical) {
    int (*delegate)(void *) = vmm_tap_delegate("aclrtFreePhysical");
    int result = delegate(physical);
    emit(6, result, 0, 0, (uintptr_t)physical, 0, 0, 0);
    return result;
}

int aclrtMemcpy(void *destination, size_t capacity, const void *source, size_t count, int kind) {
    int (*delegate)(void *, size_t, const void *, size_t, int) = vmm_tap_delegate("aclrtMemcpy");
    int result = delegate(destination, capacity, source, count, kind);
    emit(7, result, (uintptr_t)(kind == 1 ? destination : source), count, 0, 0, capacity, (uint64_t)(int64_t)kind);
    return result;
}
