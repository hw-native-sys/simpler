# Copyright (c) PyPTO Contributors.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.
# -----------------------------------------------------------------------------------------------------------
find_package(Threads REQUIRED)
add_library(simpler_region_urma SHARED region_urma.cpp)
target_include_directories(simpler_region_urma PRIVATE ${URMA_INCLUDE_DIR})
target_link_libraries(simpler_region_urma PRIVATE ${URMA_LIBRARY} Threads::Threads)
# The per-platform wheel targets build the binding and its dependencies.
# Loading the optional driver stays independent of importing the binding.
add_dependencies(_task_interface simpler_region_urma)
if(SKBUILD_MODE)
    install(TARGETS simpler_region_urma LIBRARY DESTINATION .)
else()
    set_target_properties(simpler_region_urma PROPERTIES
        LIBRARY_OUTPUT_DIRECTORY ${CMAKE_SOURCE_DIR}/python
    )
endif()
