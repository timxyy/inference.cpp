#include "inference/tensor.hpp"

#include <limits>
#include <stdexcept>
#include <utility>

namespace inference {

    Tensor::Tensor(std::vector<std::size_t> shape) : shape_(std::move(shape)) {
        if (shape_.empty()) throw std::runtime_error("Empty shape");
        std::size_t size = 1;

        for (std::size_t dimension : shape_) {
            if (dimension == 0) throw std::runtime_error("Zero dimension");
            if (dimension > std::numeric_limits<std::size_t>::max() / size)
                throw std::runtime_error("Dimension overflow");
            size *= dimension;
        }

        data_.resize(size);
    }

    std::size_t Tensor::size() const noexcept { return data_.size(); }

    std::size_t Tensor::rank() const noexcept { return shape_.size(); }

    const std::vector<std::size_t>& Tensor::shape() const noexcept { return shape_; }

    float* Tensor::data() noexcept { return data_.data(); }

    const float* Tensor::data() const noexcept { return data_.data(); }

}