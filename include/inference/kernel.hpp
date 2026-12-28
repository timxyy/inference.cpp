#pragma once

#include "inference/matrix_view.hpp"
#include "inference/tensor.hpp"
#include "inference/vector_view.hpp"

namespace inference::cpu {

    // Output must be disjoint from the input and all logical weight rows.
    void matvec(const MatrixView& weights, VectorView input, MutableVectorView output);
    // Element-wise kernels permit exact aliasing, but reject shifted overlap.
    void add_bias(MutableVectorView output, VectorView bias);
    void relu(VectorView input, MutableVectorView output);
    // Preserve shape for tensors of any rank.
    void relu(const Tensor& input, Tensor& output);

}
