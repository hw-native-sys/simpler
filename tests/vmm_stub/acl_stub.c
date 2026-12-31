#define _GNU_SOURCE
#include <fcntl.h>
#include <limits.h>
#include <stddef.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <sys/mman.h>
#include <sys/stat.h>
#include <unistd.h>

typedef struct {
    uint32_t id;
    int type;
} LocalAclMemLocation;

typedef struct {
    int handleType;
    int allocationType;
    int memAttr;
    LocalAclMemLocation location;
    uint64_t reserve;
} LocalAclPhysicalMemProp;

typedef struct {
    int flags;
    LocalAclMemLocation location;
    uint8_t rsv[12];
} LocalAclMemAccessDesc;

_Static_assert(sizeof(LocalAclMemLocation) == 8, "location ABI");
_Static_assert(sizeof(LocalAclPhysicalMemProp) == 32, "physical property ABI");
_Static_assert(offsetof(LocalAclPhysicalMemProp, reserve) == 24, "reserve ABI");
_Static_assert(sizeof(LocalAclMemAccessDesc) == 24, "access descriptor ABI");

typedef struct Physical {
    struct Physical *next;
    int descriptor;
    int caller;
    size_t bytes;
} Physical;

typedef struct Reservation {
    struct Reservation *next;
    void *address;
    size_t bytes;
    uint64_t token;
    Physical *mapped;
    void *decoy;
} Reservation;

static Physical *physical_head;
static Reservation *reservation_head;
static int current_device;
static int context_token;
static void *current_context = &context_token;
static unsigned long errors;
static const size_t maximum_bytes = 1024 * 1024;
static const char *const operations[] = {"import", "reserve", "map", "unmap", "release", "free"};
static unsigned long fault_hits;
static unsigned long fault_seen;
static unsigned long fault_occurrence;
static int fault_operation = -1;
static char attempt_trace[65536];
static char success_trace[65536];
static uint64_t expected_shareable;
static int expected_device;
static size_t expected_bytes;
static int expectations_set;

static int checkpoint_output = -1;
static int checkpoint_input = -1;

void vmm_stub_checkpoint_init(int output, int input) {
    checkpoint_output = output;
    checkpoint_input = input;
}

static void checkpoint_for_token(uint64_t phase, uint64_t address, uint64_t bytes, uint64_t token) {
    if (checkpoint_output < 0) return;
    uint64_t packet[4] = {phase, address, bytes, token};
    if (write(checkpoint_output, packet, sizeof(packet)) != sizeof(packet)) abort();
    char acknowledgement;
    if (read(checkpoint_input, &acknowledgement, 1) != 1 || acknowledgement != '1') abort();
}

void vmm_stub_checkpoint(uint64_t phase, uint64_t address, uint64_t bytes) {
    checkpoint_for_token(phase, address, bytes, expected_shareable);
}

#ifndef VMM_MODE
#define VMM_MODE 0
#endif
#ifndef VMM_NAME
#define VMM_NAME "normal"
#endif

static void append_operation(char *buffer, size_t operation) {
    size_t used = strlen(buffer);
    int written = snprintf(buffer + used, 65536 - used, "%s%s", used ? "," : "", operations[operation]);
    if (written < 0 || (size_t)written >= 65536 - used) abort();
}

static int attempt(size_t operation) {
    append_operation(attempt_trace, operation);
    if ((int)operation == fault_operation && ++fault_seen == fault_occurrence) {
        ++fault_hits;
        return 790001;
    }
    return 0;
}

static void record(size_t operation) { append_operation(success_trace, operation); }

int aclrtMemSetAccess(void *, size_t, LocalAclMemAccessDesc *, size_t);

static int invalid(void) {
    ++errors;
    return 1;
}

static size_t page_bytes(void) {
    long result = sysconf(_SC_PAGESIZE);
    return result > 0 ? (size_t)result : 0;
}

static int valid_size(size_t bytes) {
    size_t page = page_bytes();
    return page && bytes && bytes <= maximum_bytes && bytes % page == 0;
}

static Physical **find_physical(void *handle) {
    Physical **cursor = &physical_head;
    while (*cursor && (void *)*cursor != handle) cursor = &(*cursor)->next;
    return cursor;
}

static Reservation **find_reservation(void *address) {
    Reservation **cursor = &reservation_head;
    while (*cursor && (*cursor)->address != address) cursor = &(*cursor)->next;
    return cursor;
}

static int mapped_range(const void *address, size_t count) {
    uintptr_t requested = (uintptr_t)address;
    for (Reservation *reservation = reservation_head; reservation; reservation = reservation->next) {
        uintptr_t start = (uintptr_t)reservation->address;
        if (reservation->mapped && requested >= start && requested - start <= reservation->bytes &&
            count <= reservation->bytes - (requested - start)) return 1;
    }
    return 0;
}

const char *vmm_stub_identity(void) { return "simpler-vmm-stub-64b7560b1-relay-" VMM_NAME; }
unsigned long vmm_stub_errors(void) { return errors; }
const char *vmm_stub_trace(void) { return success_trace; }
const char *vmm_stub_attempt_trace(void) { return attempt_trace; }
unsigned long vmm_stub_fault_hits(void) { return fault_hits; }

void vmm_stub_expect(uint64_t token, int device, size_t bytes) {
    expectations_set = 1;
    expected_shareable = token;
    expected_device = device;
    expected_bytes = bytes;
}

int vmm_stub_fail_once(const char *operation, unsigned long occurrence) {
    if (fault_operation != -1 || !operation || !occurrence) return invalid();
    for (size_t index = 0; index < 3; ++index) {
        if (strcmp(operation, operations[index]) == 0) {
            fault_operation = (int)index;
            fault_occurrence = occurrence;
            fault_seen = 0;
            return 0;
        }
    }
    return invalid();
}

void vmm_stub_disable_fault(void) { fault_operation = -1; }

unsigned long vmm_stub_resources(const char *kind) {
    unsigned long physical_count = 0, reservation_count = 0, mapped_count = 0;
    for (Physical *physical = physical_head; physical; physical = physical->next) ++physical_count;
    for (Reservation *reservation = reservation_head; reservation; reservation = reservation->next) {
        ++reservation_count;
        if (reservation->mapped) ++mapped_count;
    }
    if (strcmp(kind, "physical") == 0) return physical_count;
    if (strcmp(kind, "reservation") == 0) return reservation_count;
    if (strcmp(kind, "mapped") == 0) return mapped_count;
    abort();
}

void *vmm_stub_newest_mapping(void) {
    for (Reservation *reservation = reservation_head; reservation; reservation = reservation->next) {
        if (reservation->mapped) return reservation->address;
    }
    return NULL;
}

void *vmm_stub_mapping_physical(void *address) {
    Reservation *reservation = *find_reservation(address);
    return reservation ? reservation->mapped : NULL;
}

int aclInit(const char *config) {
    (void)config;
    return 0;
}

int aclrtSetDevice(int device) {
    if (device < 0) return invalid();
    current_device = device;
    return 0;
}

int aclrtGetDevice(int *device) {
    if (!device) return invalid();
    *device = current_device;
    return 0;
}

int aclrtGetCurrentContext(void **context) {
    if (!context) return invalid();
    *context = current_context;
    return 0;
}

int aclrtSetCurrentContext(void *context) {
    if (!context) return invalid();
    current_context = context;
    return 0;
}

static unsigned long copy_fault_hits;

unsigned long vmm_stub_copy_fault_hits(void) { return copy_fault_hits; }

int aclrtMemcpy(void *destination, size_t capacity, const void *source, size_t count, int kind) {
    if (!destination || !source || count > capacity) return invalid();
    if (kind == 1) {
        if (!mapped_range(destination, count)) return invalid();
    } else if (kind == 2) {
        if (!mapped_range(source, count)) return invalid();
    } else {
        return invalid();
    }
    if (kind == 1 && expectations_set && count > 0 && count < expected_bytes) {
        if (VMM_MODE == 10) {
            memmove(destination, source, count - 1);
            ++copy_fault_hits;
            return 0;
        }
        if (VMM_MODE == 11) {
            uintptr_t address = (uintptr_t)destination;
            void *extra = mapped_range(destination, count + 1) ? (void *)(address + count) :
                (address > 0 && mapped_range((void *)(address - 1), count + 1) ? (void *)(address - 1) : NULL);
            if (!extra) return invalid();
            memmove(destination, source, count);
            *(unsigned char *)extra ^= 0xFF;
            ++copy_fault_hits;
            return 0;
        }
    }
    memmove(destination, source, count);
    return 0;
}

int aclrtMemGetAllocationGranularity(LocalAclPhysicalMemProp *property, int option, size_t *granularity) {
    if (!property || !granularity || option != 0) return invalid();
    *granularity = page_bytes();
    return *granularity ? 0 : invalid();
}

static int import_descriptor(int descriptor, void **handle) {
    struct stat status;
    if (fstat(descriptor, &status) != 0 || !S_ISREG(status.st_mode) || status.st_size <= 0 ||
        (uint64_t)status.st_size > maximum_bytes || !valid_size((size_t)status.st_size)) return invalid();
    int access = fcntl(descriptor, F_GETFL);
    if (access == -1 || (access & O_ACCMODE) != O_RDWR) return invalid();
    Physical *physical = calloc(1, sizeof(*physical));
    if (!physical) return invalid();
    physical->caller = descriptor;
    physical->descriptor = VMM_MODE == 4 ? descriptor : fcntl(descriptor, F_DUPFD_CLOEXEC, 3);
    if (physical->descriptor == -1) {
        free(physical);
        return invalid();
    }
    physical->bytes = (size_t)status.st_size;
    physical->next = physical_head;
    physical_head = physical;
    *handle = physical;
    return 0;
}

int aclrtMallocPhysical(void **handle, size_t bytes, const LocalAclPhysicalMemProp *property, uint64_t flags) {
    if (!handle) return invalid();
    *handle = NULL;
    if (!valid_size(bytes) || !property || flags) return invalid();
    int descriptor = memfd_create("vmm-stub-allocation", MFD_CLOEXEC);
    if (descriptor == -1) return invalid();
    int result = ftruncate(descriptor, (off_t)bytes) == 0 ? import_descriptor(descriptor, handle) : invalid();
    close(descriptor);
    return result;
}

int aclrtFreePhysical(void *handle) {
    if (attempt(5)) abort();
    Physical **slot = find_physical(handle);
    if (!*slot) return invalid();
    for (Reservation *reservation = reservation_head; reservation; reservation = reservation->next) {
        if (reservation->mapped == *slot) return invalid();
    }
    Physical *physical = *slot;
    if (VMM_MODE != 6 && close(VMM_MODE == 5 ? physical->caller : physical->descriptor) != 0) return invalid();
    *slot = physical->next;
    free(physical);
    record(5);
    return 0;
}

int aclrtReserveMemAddress(void **address, size_t bytes, size_t alignment, void *requested, uint64_t flags) {
    if (!address) return invalid();
    *address = NULL;
    if (!valid_size(bytes) || alignment || requested || flags ||
        (expectations_set && bytes != expected_bytes)) return invalid();
    int fault = attempt(1);
    if (fault) return fault;
    Reservation *reservation = calloc(1, sizeof(*reservation));
    if (!reservation) return invalid();
    reservation->address = mmap(NULL, bytes, PROT_NONE, MAP_PRIVATE | MAP_ANONYMOUS, -1, 0);
    if (reservation->address == MAP_FAILED) {
        free(reservation);
        return invalid();
    }
    if (VMM_MODE == 9 && fault_operation == 2 && fault_seen + 1 == fault_occurrence) {
        reservation->decoy = mmap(NULL, bytes, PROT_NONE, MAP_PRIVATE | MAP_ANONYMOUS, -1, 0);
        if (reservation->decoy == MAP_FAILED) {
            munmap(reservation->address, bytes);
            free(reservation);
            return invalid();
        }
    }
    reservation->bytes = bytes;
    reservation->token = expected_shareable;
    reservation->next = reservation_head;
    reservation_head = reservation;
    *address = reservation->address;
    record(1);
    checkpoint_for_token(1, (uint64_t)(uintptr_t)(reservation->decoy ? reservation->decoy : reservation->address),
                         bytes, reservation->token);
    return 0;
}

int aclrtReleaseMemAddress(void *address) {
    if (attempt(4)) abort();
    Reservation **slot = find_reservation(address);
    if (!*slot || (*slot)->mapped) return invalid();
    Reservation *reservation = *slot;
    void *reported = reservation->decoy ? reservation->decoy : reservation->address;
    if (VMM_MODE != 7 && munmap(reported, reservation->bytes) != 0) return invalid();
    checkpoint_for_token(2, (uint64_t)(uintptr_t)reported, reservation->bytes, reservation->token);
    *slot = reservation->next;
    free(reservation);
    record(4);
    return 0;
}

int aclrtMapMem(void *address, size_t bytes, size_t offset, void *handle, uint64_t flags) {
    Reservation *reservation = *find_reservation(address);
    Physical *physical = *find_physical(handle);
    if (!reservation || !physical || reservation->mapped || bytes != reservation->bytes || flags ||
        !page_bytes() || offset % page_bytes() || offset > physical->bytes || bytes > physical->bytes - offset)
        return invalid();
    struct stat status;
    if (fstat(physical->descriptor, &status) != 0 || status.st_size < 0 ||
        (uint64_t)status.st_size < offset + bytes) return invalid();
    int fault = attempt(2);
    if (fault) return fault;
    void *mapped = mmap(address, bytes, PROT_READ | PROT_WRITE,
                        (VMM_MODE == 3 ? MAP_PRIVATE : MAP_SHARED) | MAP_FIXED,
                        physical->descriptor, (off_t)offset);
    if (mapped == MAP_FAILED) return invalid();
    if (mapped != address) abort();
    if (VMM_MODE == 8) {
        void *shadow = mmap(NULL, bytes, PROT_READ | PROT_WRITE, MAP_SHARED, physical->descriptor, (off_t)offset);
        if (shadow == MAP_FAILED) abort();
    }
    reservation->mapped = physical;
    record(2);
    if (VMM_MODE == 1) {
        fputs("VMM_EDGE map\n", stderr);
        fflush(stderr);
        aclrtMemSetAccess(address, bytes, NULL, 0);
    }
    return 0;
}

int aclrtUnmapMem(void *address) {
    if (attempt(3)) abort();
    Reservation *reservation = *find_reservation(address);
    if (!reservation || !reservation->mapped) return invalid();
    if (VMM_MODE == 2) {
        fputs("VMM_EDGE unmap\n", stderr);
        fflush(stderr);
        aclrtMemSetAccess(address, reservation->bytes, NULL, 0);
    }
    void *reserved = mmap(address, reservation->bytes, PROT_NONE, MAP_PRIVATE | MAP_ANONYMOUS | MAP_FIXED, -1, 0);
    if (reserved == MAP_FAILED) return invalid();
    if (reserved != address) abort();
    reservation->mapped = NULL;
    record(3);
    return 0;
}

int aclrtMemSetAccess(void *address, size_t bytes, LocalAclMemAccessDesc *descriptors, size_t count) {
    (void)address;
    (void)bytes;
    (void)descriptors;
    (void)count;
    fputs("VMM_STUB_MEMSETACCESS_TRIPWIRE_64b7560b1\n", stderr);
    fflush(stderr);
    abort();
}

int aclrtMemExportToShareableHandle(void *handle, int kind, uint64_t flags, uint64_t *shareable) {
    if (!shareable) return invalid();
    *shareable = 0;
    Physical *physical = *find_physical(handle);
    if (!physical || kind || flags != 1) return invalid();
    *shareable = (uint64_t)physical->descriptor;
    return 0;
}

int aclrtMemImportFromShareableHandle(uint64_t shareable, int32_t device, void **handle) {
    if (!handle) return invalid();
    *handle = NULL;
    if (shareable > INT_MAX || device < 0 || device != current_device ||
        (expectations_set && (shareable != expected_shareable || device != expected_device))) return invalid();
    int fault = attempt(0);
    if (fault) return fault;
    int result = import_descriptor((int)shareable, handle);
    if (result == 0) record(0);
    return result;
}
