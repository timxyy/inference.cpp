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

## Phase 1.4 · Matrix-vector multiplication

The scalar kernel writes into a preallocated writable vector view. Input and
weights can share storage because both are read-only. Vector slices replace
whole Tensor arguments, so range checks replace object identity checks. Check
every logical weight row before writing to allow disjoint use of padding.

VectorView and MutableVectorView borrow contiguous floats. Tensor conversions
validate rank once. Raw pointer callers supply the valid length and lifetime.
Views pass by value so no elements are copied. Kernels still check lengths.

## Phase 1.4 · Element-wise kernels

Bias addition accepts two equal-length vectors, including the same vector twice.
ReLU preserves shape at any rank. Each element is independent, so both kernels
support exact in-place updates and reject shifted overlap. The Tensor ReLU
overload validates equal shapes before passing flat storage to the view kernel.

## Phase 1.5 · Forward pass

Borrow layer parameters directly from the existing vectors. Apply bias after
the dot product, then use in-place ReLU only for hidden layers. Adding bias
last can change FP32 rounding compared with the original bias-first loop.

## Phase 1.6 · Activation buffers

Validate the entire layer chain before execution. Buffer A reuses the input
vector and holds odd-indexed layer outputs. Buffer B holds even-indexed
outputs. Size each for its maximum assigned width, pass active prefixes to
kernels and shrink only the returned result. This avoids allocation in the
layer loop but the returned vector can retain spare capacity.

## Phase 1.7 · Timing

Time the public scalar matvec call including validation with a steady clock.
Verify each output after timing and keep raw samples for comparison. This
baseline covers the kernel only. Measure forward-pass allocation changes separately.

## Phase 2.1 · CPU training and inputs

Keep PyTorch and torchvision in a project-local Python environment so CMake
and the C++ runtime remain independent. Use torchvision ToTensor on grayscale
uint8 images, then flatten each image in row-major order. The C++ evaluator
should map raw pixel (r, c) to feature 28 * r + c with value pixel / 255.0f.
Already normalized exported inputs must skip the scaling step.

## Phase 2.2 · Training

Convert each MNIST split to FP32 once and reuse it across epochs to avoid
repeated per-image conversions. This costs about 209 MiB for the two feature
arrays. Check the first eight examples against ToTensor. Feed linear logits
directly to cross-entropy, which handles log-softmax internally. Save the
state dictionary separately so export can run without retraining.

## Phase 2.3 · Export

Write the two dense layers in mlp1 order with nine significant digits to
preserve FP32 values. Keep reference rows in a separate ref1 file so the
runtime model stays independent of test data. Include labels and raw scores
to measure accuracy and numerical agreement independently.

## Two-week CPU release · Planned

- Ship a portable C++17 classifier first. Export once and use the same data
  on Mac and Windows. Keep Python training and accelerator SDKs optional.
- Preserve scalar kernels as a numerical reference. Select SIMD by CPU
  features and keep thread scheduling independent of that choice. This lets
  a laptop run safely even when a specialized kernel is unavailable.
- Keep weights immutable. A per-execution context owns reusable scratch
  buffers and worker resources. Avoid shared mutable global state.
- Check correctness on native runners. Compare performance on the same
  laptop and report single-image latency separately from batch throughput.
  Transformer and accelerator work follows the release.

Record new decisions here with the reason, trade-off and any earlier choice
they replace. Move planned items into the implemented section once verified.
