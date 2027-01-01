# Project progress

**Phase 2.3 export is complete on Windows x64.** Both native Mac checks
from 2.1 remain open. Phase 1 [benchmark results](../benchmarks/README.md) remain available.

## Next task · 2.4 · Add the C++ evaluator

Follow the [two-week CPU roadmap](../ROADMAP.md#two-week-release-goal).
Load the model once and compare each prediction and full-precision output
against the [reference files](../training/README.md#export-for-c).
Report label accuracy separately. Run the [macOS build](../README.md#build-and-run-on-macos)
on native runners and record each architecture.

| Target | C++ Release | Training | Optimized paths |
| --- | --- | --- | --- |
| Windows x64 | Five tests passed, XOR(1,0) = 1 | 9,708/10,000 correct | Planned |
| macOS Apple Silicon | Pending | Optional | NEON planned |
| macOS Intel | Pending | Optional | AVX2 where supported |

The manual compatibility workflow is prepared. No hosted runs have been started.

The ignored .venv uses Python 3.10.2, torch 2.14.1+cpu, torchvision 0.29.2+cpu
and NumPy 2.2.6. Dependency checks passed. The synthetic input and cached MNIST
training image 0 (label 5) each produced ten finite CPU scores before training.

The [training script](../training/README.md#train-on-cpu) checked eight images
and labels against torchvision. The 784 → 128 → 10 model reached 97.08%
PyTorch test accuracy after five epochs. Reloading `models/local/mnist.pt`
reproduced the count in `models/local/mnist.json` with all 100,000 logits finite.
All 101,770 exported parameters round-tripped to identical FP32 values in Python.
An ad hoc check ran the Windows Release CLI separately for each example.
All 100 predictions matched PyTorch and all 1,000 printed scores met Phase 1
tolerance. Both got 99/100 labels correct on this subset. The tiny fixture
matched on all three predictions and six scores, with 2/3 labels correct.
All five Release tests passed. The CLI rounds scores for display, so repeat
the checks directly on the C++ floats in 2.4.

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
