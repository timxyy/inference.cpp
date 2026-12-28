#pragma once

#include <cstddef>
#include <vector>

namespace inference {
    class Tensor {
    public:
        explicit Tensor(std::vector<std::size_t> shape);

        std::size_t size() const noexcept;
        std::size_t rank() const noexcept;
        const std::vector<std::size_t>& shape() const noexcept;

        float* data() noexcept;
        const float* data() const noexcept;

    private:
        std::vector<std::size_t> shape_;
        std::vector<float> data_;
    };
}