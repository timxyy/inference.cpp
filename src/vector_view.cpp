#include "inference/vector_view.hpp"
#include "inference/tensor.hpp"

#include <stdexcept>

namespace inference {

    VectorView::VectorView(const float* data, std::size_t size) : data_(data), size_(size) {
        if (!data_ || size_ == 0) throw std::invalid_argument("Expected nonempty vector storage");
    }

    VectorView::VectorView(const Tensor& tensor) : VectorView(tensor.data(), tensor.size()) {
        if (tensor.rank() != 1) throw std::invalid_argument("Expected a 1D tensor");
    }

    MutableVectorView::MutableVectorView(float* data, std::size_t size) : data_(data), size_(size) {
        if (!data_ || size_ == 0) throw std::invalid_argument("Expected nonempty vector storage");
    }

    MutableVectorView::MutableVectorView(Tensor& tensor) : MutableVectorView(tensor.data(), tensor.size()) {
        if (tensor.rank() != 1) throw std::invalid_argument("Expected a 1D tensor");
    }

    float& MutableVectorView::operator()(std::size_t i) const {
        if (i >= size_) throw std::out_of_range("Invalid coordinates");
        return data_[i];
    }

    std::size_t VectorView::size() const noexcept { return size_; }

    const float* VectorView::data() const noexcept { return data_; }

    float VectorView::operator()(std::size_t i) const {
        if (i >= size_) throw std::out_of_range("Invalid coordinates");
        return data_[i];
    }

}
