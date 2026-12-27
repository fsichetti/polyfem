# The conservative Jacobian checks on miso2 (Validity.hpp/.cpp), as a library of their own:
# miso2 is C++23 (gnu++23) and needs -frounding-math -mavx2 -mfma, which polyfem (C++17) does
# not take, so Validity.cpp is the one translation unit that includes miso2, and its header
# shows polyfem only Eigen and standard types. polyfem::utils::Jacobian calls it.

include(miso2)

add_library(polyfem_miso2 STATIC
    "${CMAKE_CURRENT_SOURCE_DIR}/Validity.hpp"
    "${CMAKE_CURRENT_SOURCE_DIR}/Validity.cpp"
)
add_library(polyfem::miso2 ALIAS polyfem_miso2)
target_include_directories(polyfem_miso2 PUBLIC "${POLYFEM_INCLUDE_DIR}")
target_compile_features(polyfem_miso2 PRIVATE cxx_std_23)
set_target_properties(polyfem_miso2 PROPERTIES CXX_EXTENSIONS ON)
target_link_libraries(polyfem_miso2 PRIVATE miso2::miso2)
target_link_libraries(polyfem_miso2 PUBLIC Eigen3::Eigen)
# Eigen in this unit must be the Eigen of polyfem's units: they build with EIGEN_DONT_VECTORIZE
# (a public definition of ipc-toolkit), under which Eigen pads no allocation (EIGEN_MAX_ALIGN_BYTES
# 0, plain malloc and free), and the Eigen objects the checks return are freed by the caller. The
# same definitions here keep the two allocators the same, whatever -m flags each side has;
# utils::Jacobian checks it at run time (validity::eigen_plain_malloc) rather than corrupt the heap.
target_compile_definitions(polyfem_miso2 PRIVATE EIGEN_DONT_VECTORIZE=1 EIGEN_STACK_ALLOCATION_LIMIT=0)

target_link_libraries(polyfem PRIVATE polyfem::miso2)
target_compile_definitions(polyfem PUBLIC POLYFEM_WITH_MISO)
