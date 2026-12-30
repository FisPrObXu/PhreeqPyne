# Native ICDR kernel: shared by the Python workflow (ctypes) and the project
# PHREEQC branch.  One numerical implementation, two entry points.

set(ICDR_SOURCES
  src/geometry.cpp
  src/icdr_kernel.cpp
  src/thermo.cpp
)

add_library(icdr_core STATIC ${ICDR_SOURCES})
target_include_directories(icdr_core PUBLIC ${CMAKE_CURRENT_SOURCE_DIR}/include)
target_compile_features(icdr_core PUBLIC cxx_std_14)
if(MSVC)
  target_compile_options(icdr_core PUBLIC /W4 /utf-8)
endif()

add_library(icdr SHARED ${ICDR_SOURCES})
target_include_directories(icdr PUBLIC ${CMAKE_CURRENT_SOURCE_DIR}/include)
target_compile_definitions(icdr PRIVATE ICDR_BUILD_SHARED)
if(MSVC)
  target_compile_options(icdr PRIVATE /W4 /utf-8)
endif()
set_target_properties(icdr PROPERTIES
  OUTPUT_NAME icdr
  RUNTIME_OUTPUT_DIRECTORY "${CMAKE_BINARY_DIR}/bin"
  LIBRARY_OUTPUT_DIRECTORY "${CMAKE_BINARY_DIR}/bin"
  ARCHIVE_OUTPUT_DIRECTORY "${CMAKE_BINARY_DIR}/lib")

add_executable(icdr_selftest tests/icdr_selftest.cpp)
target_link_libraries(icdr_selftest PRIVATE icdr_core)
set_target_properties(icdr_selftest PROPERTIES
  RUNTIME_OUTPUT_DIRECTORY "${CMAKE_BINARY_DIR}/bin")
