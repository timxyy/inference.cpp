# Design decisions

## Phase 0 · Implemented

| Decision | Reason |
| --- | --- |
| C++17, CMake and a static library shared by the CLI and tests | Exercise the same implementation from multiple programs and keep the CPU build simple. |
| Separate model loading from CPU execution | File parsing and validation can stay independent of later device memory management. |
| Store FP32 weights in row-major order with shape [outputs, inputs] | Each output neuron reads one contiguous row. Bias has one entry per output. |
| Apply ReLU to hidden layers and leave the final layer linear | Retain negative scores. The caller can choose how to interpret them. |
| Use bounded text format `mlp1` and hand-written XOR weights | Keep every parameter inspectable and make correctness tests runnable offline. |

See the [model API](../include/inference/model.hpp), [CPU loop](../src/cpu.cpp)
and [tests](../tests/test.cpp).

## Phase 1.1 · Implemented

The tensor owns a contiguous vector of floats. Its size comes from the vector
so there is no second element count to keep synchronized. Check each dimension
before multiplying and allocate once after validation. Empty shapes and zero
dimensions are unsupported in this first implementation.

## Phase 1.2–1.3 · Implemented

MatrixView borrows a read-only pointer and measures stride in floats. Submatrices
retain their parent's stride without copying. The constructor checks the last
accessible offset for overflow. The caller must provide enough live storage
because the pointer carries no length. Coordinate checks exclude padding.

## Phase 1 · Planned

- Keep scalar kernels as a correctness reference. Reuse activation buffers
  to avoid per-layer allocation. Measure kernel time separately from setup.
- Defer SIMD, threading and CUDA until the [roadmap](../ROADMAP.md) calls for
  them. The baseline should make later speedups reproducible.

Record new decisions here with the reason, trade-off and any earlier choice
they replace. Move planned items into the implemented section once verified.
