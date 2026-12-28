#pragma once

#include <cstddef>

namespace inference {

    class Tensor;

    // Borrow contiguous floats. The caller keeps the entire range alive.
    // A raw range has no shape metadata. Tensor conversions require rank one.
    class VectorView {
    public:
        VectorView(const float* data, std::size_t size);
        VectorView(const Tensor& tensor);
        VectorView(const Tensor&&) = delete;

        const float* data() const noexcept;

        std::size_t size() const noexcept;

        float operator()(std::size_t i) const;

    private:
        const float* data_;
        std::size_t size_;
    };

    class MutableVectorView {
    public:
        MutableVectorView(float* data, std::size_t size);
        MutableVectorView(Tensor& tensor);

        float* data() const noexcept { return data_; }
        std::size_t size() const noexcept { return size_; }
        float& operator()(std::size_t i) const;
        operator VectorView() const { return VectorView(data_, size_); }

    private:
        float* data_;
        std::size_t size_;
    };

}
