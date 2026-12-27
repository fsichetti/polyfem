# miso2: robust solve, minimize and earliest-time searches over polynomials in
# Bernstein form, with interval arithmetic and branch and bound. It certifies
# the Jacobian determinant of an element (polyfem::miso2 in
# src/polyfem/miso2/Validity.cpp). It brings its own interval library (tight).
#
# miso2 is C++23 and sets -frounding-math -mavx2 -mfma on its interface:
# every target linking it compiles with them, which is why only the one
# translation unit in src/polyfem/miso2 links it.

if(TARGET miso2::miso2)
    return()
endif()

message(STATUS "Third-party: creating target 'miso2::miso2'")

include(CPM)
CPMAddPackage("gl:minimize-solve/miso2#57c50ecb496b981b6fab40ef6347a400a0ef1e37")
