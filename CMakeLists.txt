cmake_minimum_required(VERSION 3.20)
project(inference LANGUAGES CXX)

add_library(inference STATIC
    src/model.cpp
    src/cpu.cpp
    src/tensor.cpp
    src/matrix_view.cpp
    src/vector_view.cpp
    src/kernel.cpp
)
target_include_directories(inference PUBLIC include)
target_compile_features(inference PUBLIC cxx_std_17)

add_executable(infer src/main.cpp)
target_link_libraries(infer PRIVATE inference)

add_executable(matvec_bench benchmarks/matvec.cpp)
target_link_libraries(matvec_bench PRIVATE inference)
target_compile_definitions(matvec_bench PRIVATE
  BUILD_INFO="${CMAKE_CXX_COMPILER_ID} ${CMAKE_CXX_COMPILER_VERSION} $<CONFIG>")

add_executable(traversal_bench benchmarks/traversal.cpp)
target_compile_features(traversal_bench PRIVATE cxx_std_17)

include(CTest)
if(BUILD_TESTING)
  add_executable(inference_tests tests/test.cpp)
  target_link_libraries(inference_tests PRIVATE inference)
  add_test(NAME cpu COMMAND inference_tests "${CMAKE_CURRENT_SOURCE_DIR}/models/xor.txt")
  add_test(NAME cli COMMAND infer "${CMAKE_CURRENT_SOURCE_DIR}/models/xor.txt" 1 0)
  set_tests_properties(cli PROPERTIES PASS_REGULAR_EXPRESSION "^1")

  # Build a separate test executable and link it to the engine.
  add_executable(tensor_tests tests/tensor_test.cpp)
  target_link_libraries(tensor_tests PRIVATE inference)
  add_test(NAME tensor COMMAND tensor_tests)

  add_executable(matrix_view_tests tests/matrix_view_test.cpp)
  target_link_libraries(matrix_view_tests PRIVATE inference)
  add_test(NAME matrix_view COMMAND matrix_view_tests)

  add_executable(kernel_tests tests/kernel_test.cpp)
  target_link_libraries(kernel_tests PRIVATE inference)
  add_test(NAME kernels COMMAND kernel_tests)
endif()
