# Project progress

**Phase 1 is complete through step 1.3.**

## Next task · 1.4 · Extract scalar CPU kernels

Start with matrix-vector multiplication using MatrixView. Compare packed and
padded inputs against hand calculations and a double-precision reference.
Add bias and ReLU separately. Keep the forward pass intact until step 1.5.

## Phase 1 checklist

- [x] 1.1 Implement contiguous FP32 storage and checked shape sizing.
- [x] 1.2 Add a non-owning matrix view with rows, columns and row stride in elements.
- [x] 1.3 Test indexing, invalid shapes, bounds and padded rows.
- [ ] 1.4 Extract matrix-vector multiplication, bias addition and ReLU. Compare
      with a double-precision reference using the [roadmap](../ROADMAP.md) tolerance.
- [ ] 1.5 Use those kernels in the forward pass and verify XOR and negative outputs.
- [ ] 1.6 Reuse two activation buffers across layers of different widths.
- [ ] 1.7 Record Release benchmark results in `benchmarks/` using the roadmap protocol.
- [ ] 1.8 Compare row-wise and column-wise traversal and explain the measured difference.
- [ ] 1.9 Compare the results with the Phase 1 correctness and benchmark criteria.

## Last verified state

Windows x64 Release build passed all four CTest tests (`cpu`, `cli`, `tensor`, `matrix_view`).
Matrix view tests cover packed and padded layouts, shared submatrices, invalid
arguments, coordinate bounds and both multiply and add overflow.
The new tensor test covers 2 × 3 shape, six zero-initialized floats, mutable
and const access, empty shapes, zero dimensions and element-count overflow.
No known blockers. Benchmarks are pending.

See the [build and test commands](../README.md#build-and-run-on-windows).
