#pragma once

#include <cstddef>

namespace inference {

    class MatrixView {
    public:
        MatrixView(const float* data, std::size_t rows, std::size_t cols, std::size_t stride);

        const float* data() const noexcept;

        std::size_t rows() const noexcept;
        std::size_t cols() const noexcept;
        std::size_t stride() const noexcept;

        float operator()(std::size_t row, std::size_t col) const;

    private:
        const float* data_;
        std::size_t rows_;
        std::size_t cols_;
        std::size_t stride_;
    };

}