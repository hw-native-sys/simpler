#define _GNU_SOURCE
#include <dlfcn.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <unistd.h>

static int armed;
static uint64_t entries;

void *vmm_copy_sentry_delegate(void) {
    void *target = dlsym(RTLD_NEXT, "aclrtMemcpy");
    if (!target) abort();
    return target;
}

void vmm_copy_sentry_arm(int value) {
    if (value != 0 && value != 1) abort();
    armed = value;
}

int vmm_copy_sentry_armed(void) { return armed; }
uint64_t vmm_copy_sentry_entries(void) { return entries; }

int aclrtMemcpy(void *destination, size_t capacity, const void *source, size_t count, int kind) {
    ++entries;
    if (armed) {
        fprintf(stderr, "VMM_COPY_ENTRY_SENTRY_64b7560b1 pid=%ld entries=%llu kind=%d capacity=%zu count=%zu\n",
                (long)getpid(), (unsigned long long)entries, kind, capacity, count);
        fflush(stderr);
        abort();
    }
    int (*delegate)(void *, size_t, const void *, size_t, int) = vmm_copy_sentry_delegate();
    return delegate(destination, capacity, source, count, kind);
}
