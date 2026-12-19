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
#include <stdint.h>

// C ABI used by the Python driver. This header is included by C++ only.
extern "C" {

const char *region_urma_open(const char *device, uint32_t eid_index, void **out, void *identity, uint32_t size);
const char *region_urma_connect(void *obj, const void *identity, uint32_t size);
const char *region_urma_send(void *obj, const void *data, uint32_t n, uint32_t timeout_ms);
const char *region_urma_recv(void *obj, void *data, uint32_t capacity, uint32_t *n, uint32_t timeout_ms);
const char *region_urma_close(void **obj);

}  // extern "C"
