#include "inference/tensor.hpp"

#include <iostream>
#include <limits>
#include <stdexcept>
#include <vector>

using inference::Tensor;

void check(bool condition, const char* message) {
    if (!condition) {
        throw std::runtime_error(message);
    }
}

void test_construction() {
    Tensor tensor({2, 3});

    check(tensor.shape() == std::vector<std::size_t>{2, 3},
          "Incorrect tensor shape");

    check(tensor.size() == 6,
          "Incorrect tensor size");

    check(tensor.data() != nullptr,
          "Tensor storage was not allocated");
}

void test_storage() {
    Tensor tensor({2, 3});
    check(tensor.size() == 6, "Expected six floats");

    // Write two rows, [1, 2, 3] and [4, 5, 6], through the mutable pointer.
    float* values = tensor.data();
    for (std::size_t i = 0; i < tensor.size(); ++i) {
        check(values[i] == 0.0f, "Expected zero-initialized storage");
        values[i] = static_cast<float>(i + 1);
    }

    // A const reference calls the read-only data() overload on the same object.
    const Tensor& read_only = tensor;
    check(read_only.data() == values, "The data pointers differ");
    for (std::size_t i = 0; i < tensor.size(); ++i) {
        check(read_only.data()[i] == static_cast<float>(i + 1),
              "Stored value did not survive readback");
    }
}

void expect_rejected(const std::vector<std::size_t>& shape, const char* message) {
    try {
        Tensor tensor(shape);
    } catch (const std::runtime_error&) {
        return; // The constructor rejected the shape as expected.
    }
    // Keep this outside the try block so we cannot catch our own test failure.
    throw std::runtime_error(message);
}

void test_invalid_shapes() {
    expect_rejected({}, "Accepted an empty shape");
    expect_rejected({2, 0, 3}, "Accepted a zero dimension");

    // Without the overflow check, this product would wrap to zero.
    const auto max = std::numeric_limits<std::size_t>::max();
    expect_rejected({max / 2 + 1, 2}, "Accepted an overflowing element count");
}

int main() {
    try {
        test_construction();
        test_storage();
        test_invalid_shapes();
        std::cout << "All tensor tests passed\n";
        return 0;
    } catch (const std::exception& error) {
        std::cerr << "Tensor test failed: " << error.what() << '\n';
        return 1;
    }
}
