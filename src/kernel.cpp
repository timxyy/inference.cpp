#include "inference/kernel.hpp"

#include <algorithm>
#include <functional>
#include <stdexcept>

namespace inference::cpu {
    namespace {
        // Compare half-open ranges. Adjacent slices may share an endpoint.
        bool overlaps(const float* a, std::size_t n, const float* b, std::size_t m) {
            std::less<const float*> before;
            return before(a, b + m) && before(b, a + n);
        }

        void check_elementwise(VectorView input, MutableVectorView output) {
            if (input.size() != output.size()) throw std::invalid_argument("Vector lengths do not match");
            if (input.data() != output.data() && overlaps(input.data(), input.size(), output.data(), output.size()))
                throw std::invalid_argument("Partially overlapping vectors");
        }
    }

    void matvec(const MatrixView& weights, VectorView input, MutableVectorView output) {
        if (input.size() != weights.cols() || output.size() != weights.rows())
            throw std::invalid_argument("Vector lengths do not match matrix dimensions");

        const float* x = input.data();
        float* y = output.data();
        if (overlaps(x, input.size(), y, output.size())) throw std::invalid_argument("Input and output overlap");

        // Validate every row before writing any result. Padding is outside the matrix.
        for (std::size_t row = 0; row < weights.rows(); ++row) {
            const float* start = weights.data() + row * weights.stride();
            if (overlaps(start, weights.cols(), y, output.size()))
                throw std::invalid_argument("Output and weights overlap");
        }

        for (std::size_t row = 0; row < weights.rows(); ++row) {
            float sum = 0;
            for (std::size_t col = 0; col < weights.cols(); ++col)
                sum += weights(row, col) * x[col];
            y[row] = sum;
        }
    }

    void add_bias(MutableVectorView output, VectorView bias) {
        check_elementwise(bias, output);
        const float* b = bias.data();
        for (std::size_t i = 0; i < output.size(); ++i)
            output.data()[i] += b[i];
    }

    void relu(VectorView input, MutableVectorView output) {
        check_elementwise(input, output);
        const float* x = input.data();
        for (std::size_t i = 0; i < output.size(); ++i)
            output.data()[i] = std::max(0.0f, x[i]);
    }

    void relu(const Tensor& input, Tensor& output) {
        if (input.shape() != output.shape()) throw std::invalid_argument("Tensor shapes do not match");

        // Once shapes agree, ReLU can process the flat storage at any rank.
        relu({input.data(), input.size()}, {output.data(), output.size()});
    }

}
