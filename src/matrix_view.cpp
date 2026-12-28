#include "inference/matrix_view.hpp"

#include <limits>
#include <stdexcept>

namespace inference {

    MatrixView::MatrixView(const float* data, std::size_t rows, std::size_t cols, std::size_t stride)
        : data_(data), rows_(rows), cols_(cols), stride_(stride) {
        if (data_ == nullptr) throw std::invalid_argument("Invalid pointer");
        if (cols < 1 || rows < 1) throw std::invalid_argument("Invalid dimensions");
        if (stride < cols) throw std::invalid_argument("Invalid stride");
        if (rows_ - 1 > (std::numeric_limits<std::size_t>::max() - (cols_ - 1)) / stride_)
            throw std::overflow_error("Offset overflow");
    }

    std::size_t MatrixView::rows() const noexcept { return rows_; }

    std::size_t MatrixView::cols() const noexcept { return cols_; }

    std::size_t MatrixView::stride() const noexcept { return stride_; }

    const float* MatrixView::data() const noexcept { return data_; }

    float MatrixView::operator()(std::size_t row, std::size_t col) const {
        if (row >= rows_ || col >= cols_) throw std::out_of_range("Invalid coordinates");
        return data_[row * stride_ + col];
    }

}