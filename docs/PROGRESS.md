# Project progress

**Phase 1 is complete.** The [benchmark report](../benchmarks/README.md)
records the scalar baseline and traversal experiments.

## Next task · 2.1 · Prepare a trained MNIST classifier

Train or obtain a 784 → 128 → 10 network with hidden ReLU and linear output.
Record the input preprocessing so the C++ evaluator can reproduce it.

## Phase 1 checklist

- [x] 1.1 Implement contiguous FP32 storage and checked shape sizing.
- [x] 1.2 Add a non-owning matrix view with rows, columns and row stride in elements.
- [x] 1.3 Test indexing, invalid shapes, bounds and padded rows.
- [x] 1.4 Extract matrix-vector multiplication, bias addition and ReLU. Compare
      with a double-precision reference using the [roadmap](../ROADMAP.md) tolerance.
- [x] 1.5 Use those kernels in the forward pass and verify XOR and negative outputs.
- [x] 1.6 Reuse two activation buffers across layers of different widths.
- [x] 1.7 Record Release benchmark results in `benchmarks/` using the roadmap protocol.
- [x] 1.8 Compare row-wise and column-wise traversal and explain the measured difference.
- [x] 1.9 Compare the results with the Phase 1 correctness and benchmark criteria.

## Last verified state

Windows x64 Release passed all five CTest tests including `kernels`.
The Phase 1 review verified the FP64 tolerance checks and 100 saved samples
per width (128, 512 and 2048) with CPU, compiler, thread count, median and p95.
All 1,000 measured traversal pairs passed exact sum checks across ten layouts.
Buffer tests checked exact outputs for 4 → 8 → 2 → 16 → 3 and extensions
to 5 and then 7 outputs. A disconnected layer was rejected. Allocation
placement was reviewed in source, with no runtime allocation measurements.
All three kernels now run on borrowed arrays. Tests cover Tensor conversions,
view bounds, shifted overlap, adjacent slices and a complete dense layer.
The integrated forward pass passed all XOR inputs, the negative linear output
test and a 2 → 3 → 1 network with hidden bias and a final score of −5.
Bias tests cover exact results, doubling, rank and length. ReLU tests cover
in-place and separate 2 × 3 outputs and reject different shapes even at equal size.
The padded example returned [20, 47]. Matvec passed rank, size and alias checks
and matched the double reference within tolerance for 1 × 1, 7 × 3, padded
5 × 257 and 128 × 784 matrices.
Matrix view tests cover packed and padded layouts, shared submatrices, invalid
arguments, coordinate bounds and both multiply and add overflow.
The new tensor test covers 2 × 3 shape, six zero-initialized floats, mutable
and const access, empty shapes, zero dimensions and element-count overflow.
All 300 timed matvec outputs passed the double reference check. CSV medians
and p95 values matched the printed summary. No known blockers.

See the [build and test commands](../README.md#build-and-run-on-windows).
