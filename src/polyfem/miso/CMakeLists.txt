# The conservative Jacobian checks on miso (Validity.hpp/.cpp), as a library of their own:
# miso is C++23 (gnu++23) and needs -frounding-math and the SIMD flags of its interval
# library tight, which polyfem (C++17) does not take, so Validity.cpp is the one translation
# unit that includes miso, and its header shows polyfem only Eigen and standard types.
# polyfem::utils::Jacobian calls it.

include(miso)

add_library(polyfem_miso STATIC
    "${CMAKE_CURRENT_SOURCE_DIR}/Validity.hpp"
    "${CMAKE_CURRENT_SOURCE_DIR}/Validity.cpp"
)
add_library(polyfem::miso ALIAS polyfem_miso)
target_include_directories(polyfem_miso PUBLIC "${POLYFEM_INCLUDE_DIR}")
target_compile_features(polyfem_miso PRIVATE cxx_std_23)
set_target_properties(polyfem_miso PROPERTIES CXX_EXTENSIONS ON)
target_link_libraries(polyfem_miso PRIVATE miso2::miso2)
target_link_libraries(polyfem_miso PUBLIC Eigen3::Eigen)
# Eigen in this unit and in polyfem's units must allocate alike: the Eigen objects the checks
# return are freed by the caller. Both take Eigen's configuration from the Eigen3::Eigen target;
# ipc-toolkit (with its SIMD on, the default) defines EIGEN_DONT_VECTORIZE there, under which no
# allocation is padded, so the units agree whatever -m flags each has. Without that definition
# Eigen pads allocations to the vector width of the unit's own -m flags, so this unit's SIMD
# flags (TIGHT_SIMD) must not exceed the baseline polyfem's units build with: on x86 that is
# SSE2 (the other architectures have no option above their baseline).
get_target_property(_miso_eigen_definitions Eigen3::Eigen INTERFACE_COMPILE_DEFINITIONS)
if(NOT _miso_eigen_definitions MATCHES "EIGEN_DONT_VECTORIZE" AND _miso_processor MATCHES "^(x86_64|amd64)$" AND NOT TIGHT_SIMD MATCHES "^(SSE2|NONE)$")
    message(FATAL_ERROR "src/polyfem/miso: Eigen vectorizes (no EIGEN_DONT_VECTORIZE on the Eigen target) while miso builds with TIGHT_SIMD=${TIGHT_SIMD}, so the two Eigen allocators may differ; set EIGEN_DONT_VECTORIZE=ON or TIGHT_SIMD=SSE2")
endif()
# The limb level of the checks: how many times a box whose precision runs out in doubles is
# rebuilt in block floating point (miso's precision relaunch; 0 to miso's relaunch::limbLevels).
# At 0 such a box is reported unresolved. Every level lengthens the compile of Validity.cpp
# considerably, as it instantiates the searches once more.
set(POLYFEM_MISO_LIMB_LEVELS 0 CACHE STRING "Limb level of the miso checks: precision relaunches of a box whose precision runs out in doubles (0: none, reported unresolved)")
target_compile_definitions(polyfem_miso PRIVATE POLYFEM_MISO_LIMB_LEVELS=${POLYFEM_MISO_LIMB_LEVELS})
# polyfem's own public definition (CMakeLists.txt), which this private dependency does not inherit.
target_compile_definitions(polyfem_miso PRIVATE EIGEN_STACK_ALLOCATION_LIMIT=0)

target_link_libraries(polyfem PRIVATE polyfem::miso)
target_compile_definitions(polyfem PUBLIC POLYFEM_WITH_MISO)
