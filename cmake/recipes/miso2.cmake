# miso2: robust solve, minimize and earliest-time searches over polynomials in
# Bernstein form, with interval arithmetic and branch and bound. It certifies
# the Jacobian determinant of an element (polyfem::miso2 in
# src/polyfem/miso2/Validity.cpp). It brings its own interval library (tight).
#
# miso2 is C++23 and sets -frounding-math on its interface; tight sets the
# flags of the SIMD instruction set it is configured for (its cache variable
# TIGHT_SIMD: AUTO, AVX2, SSE2, ARMNEON or NONE; AUTO, the default, picks the
# configuring machine's). Every target linking miso2 compiles with them, which
# is why only the one translation unit in src/polyfem/miso2 links it. A
# portable build asks for SSE2 on x86-64, which every x86-64 processor runs.

if(TARGET miso2::miso2)
    return()
endif()

message(STATUS "Third-party: creating target 'miso2::miso2'")

string(TOLOWER "${CMAKE_SYSTEM_PROCESSOR}" _miso2_processor)
if(POLYFEM_PORTABLE_BUILD AND _miso2_processor MATCHES "^(x86_64|amd64)$" AND NOT DEFINED TIGHT_SIMD)
    set(TIGHT_SIMD "SSE2" CACHE STRING "SIMD instruction set of tight and miso2 (AUTO, AVX2, SSE2, ARMNEON, NONE)")
endif()

include(CPM)
CPMAddPackage("gl:minimize-solve/miso2#2b3a0e6c7fb74b9fcf782cb08b6a0c499e65e1a4")
