cmake_minimum_required(VERSION 3.16)
if(NOT DEFINED CANN_SDK_ROOT OR NOT DEFINED NPU_ARCH OR NOT DEFINED SINKHORN_SOURCE_DIR)
    message(FATAL_ERROR "Set CANN_SDK_ROOT, NPU_ARCH and SINKHORN_SOURCE_DIR explicitly")
endif()
find_package(ASC REQUIRED)
project(cann_next_sinkhornnorm LANGUAGES ASC CXX)
set(CMAKE_CXX_STANDARD 17)
# main bounds object paths; retain the local frozen-source copy as well,
# because a smaller path limit alone failed in this encoded workspace.
set(CMAKE_OBJECT_PATH_MAX 240)
# Compile a copy of the frozen candidate inside the build tree. This keeps
# generated object paths short, even when the workspace encodes a full branch.
file(COPY "${SINKHORN_SOURCE_DIR}/" DESTINATION "${CMAKE_CURRENT_BINARY_DIR}/candidate")
set(CANDIDATE_BUILD_DIR "${CMAKE_CURRENT_BINARY_DIR}/candidate")
add_executable(sinkhorn_runner runner.cpp
    ${CANDIDATE_BUILD_DIR}/sinkhornnorm_plan.cpp
    ${CANDIDATE_BUILD_DIR}/sinkhornnorm_resident.asc)
set_target_properties(sinkhorn_runner PROPERTIES LINKER_LANGUAGE ASC)
target_include_directories(sinkhorn_runner PRIVATE ${CANDIDATE_BUILD_DIR}
    ${CANN_SDK_ROOT}/include ${CANN_SDK_ROOT}/asc/include)
target_link_directories(sinkhorn_runner PRIVATE ${CANN_SDK_ROOT}/lib64)
target_link_libraries(sinkhorn_runner PRIVATE ascendcl runtime tiling_api platform unified_dlog dl m)
target_compile_options(sinkhorn_runner PRIVATE $<$<COMPILE_LANGUAGE:ASC>:--npu-arch=${NPU_ARCH}>)

