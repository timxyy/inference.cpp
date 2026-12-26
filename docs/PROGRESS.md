# Project progress

**Phase 0 is complete. Phase 1 is ready to start.**

## Next task · 1.1 · Own the data

Start with a 2 × 3 tensor containing six floats. Sketch its memory layout,
then implement a small owning CPU tensor in `include/inference/tensor.hpp`
and `src/tensor.cpp`. Register the source with the library in `CMakeLists.txt`.
Keep the existing forward pass intact until the kernels have tests.

**First checkpoint** — A test constructs a 2 × 3 tensor, verifies the shape
and six contiguous elements, and checks that an overflowing element count
is rejected before allocation. The existing CPU and CLI tests still pass.

## Phase 1 checklist

- [ ] 1.1 Implement contiguous FP32 storage and checked shape sizing.
- [ ] 1.2 Add a non-owning matrix view with rows, columns and row stride in elements.
- [ ] 1.3 Test indexing, invalid shapes, bounds and padded rows.
- [ ] 1.4 Extract matrix-vector multiplication, bias addition and ReLU. Compare
      with a double-precision reference using the [roadmap](../ROADMAP.md) tolerance.
- [ ] 1.5 Use those kernels in the forward pass and verify XOR and negative outputs.
- [ ] 1.6 Reuse two activation buffers across layers of different widths.
- [ ] 1.7 Record Release benchmark results in `benchmarks/` using the roadmap protocol.
- [ ] 1.8 Compare row-wise and column-wise traversal and explain the measured difference.
- [ ] 1.9 Compare the results with the Phase 1 correctness and benchmark criteria.

## Last verified state

The Phase 0 Release build succeeded on Windows x64 with Visual Studio 2022.
Both CTest targets passed (`cpu` and `cli`). The tests cover all four XOR inputs,
negative linear outputs, malformed files, shape mismatch and a CLI prediction.
No Phase 1 code or performance measurements exist yet. No known blockers.

See the [build and test commands](../README.md#build-and-run-on-windows).
