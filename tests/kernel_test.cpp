#include "inference/kernel.hpp"

#include <cmath>
#include <iostream>
#include <limits>
#include <stdexcept>
#include <type_traits>
#include <vector>

using inference::MatrixView;
using inference::MutableVectorView;
using inference::Tensor;
using inference::VectorView;
using inference::cpu::add_bias;
using inference::cpu::matvec;
using inference::cpu::relu;

void test_padded_example() {
    const float weights[] = {1, 2, 3, -99, 4, 5, 6, -99};
    Tensor input({3}), output({2});
    input.data()[0] = 2;
    input.data()[1] = 3;
    input.data()[2] = 4;
    matvec(MatrixView(weights, 2, 3, 4), input, output);
    if (output.data()[0] != 20 || output.data()[1] != 47)
        throw std::runtime_error("Expected [20, 47] for padded matrix");
}

void test_reference(std::size_t rows, std::size_t cols, std::size_t stride) {
    // Poison padding so an accidental read propagates into the result.
    std::vector<float> weights(rows * stride, std::numeric_limits<float>::quiet_NaN());
    Tensor input({cols}), output({rows});
    for (std::size_t c = 0; c < cols; ++c)
        input.data()[c] = (int(c % 11) - 5) / 7.0f;
    for (std::size_t r = 0; r < rows; ++r)
        for (std::size_t c = 0; c < cols; ++c)
            weights[r * stride + c] = (int((r * 7 + c * 3) % 19) - 9) / 11.0f;

    matvec(MatrixView(weights.data(), rows, cols, stride), input, output);
    for (std::size_t r = 0; r < rows; ++r) {
        double expected = 0;
        for (std::size_t c = 0; c < cols; ++c)
            expected += static_cast<double>(weights[r * stride + c]) * input.data()[c];
        const double actual = output.data()[r];
        if (!std::isfinite(actual) || std::abs(actual - expected) > 1e-4 + 1e-4 * std::abs(expected)) {
            std::cerr << rows << 'x' << cols << " row " << r << " expected " << expected << ", got " << actual << '\n';
            throw std::runtime_error("matvec disagrees with double reference");
        }
    }
}

void expect_invalid(MatrixView weights, const Tensor& input, Tensor& output, const char* message) {
    try {
        matvec(weights, input, output);
    } catch (const std::invalid_argument&) {
        return;
    }
    throw std::runtime_error(message);
}

void test_validation() {
    const float data[] = {1, 2, 3, 4};
    MatrixView square(data, 2, 2, 2);
    Tensor x({2}), y({2}), rank_two({1, 2}), wrong_size({3}), scalar_input({1});
    expect_invalid(square, rank_two, y, "Accepted rank-two input");
    expect_invalid(square, x, rank_two, "Accepted rank-two output");
    expect_invalid(square, wrong_size, y, "Accepted wrong input length");
    expect_invalid(square, x, wrong_size, "Accepted wrong output length");
    expect_invalid(square, x, x, "Accepted in-place matvec");
    expect_invalid(MatrixView(y.data(), 2, 1, 1), scalar_input, y, "Overwrote weights");

    // The two read-only operands may share storage.
    x.data()[0] = 3;
    x.data()[1] = 4;
    matvec(MatrixView(x.data(), 1, 2, 2), x, scalar_input);
    if (scalar_input.data()[0] != 25) throw std::runtime_error("Shared input dot product failed");
}

template <class Action> void expect_invalid(Action action, const char* message) {
    try {
        action();
    } catch (const std::invalid_argument&) {
        return;
    }
    throw std::runtime_error(message);
}

void test_bias() {
    Tensor output({2}), bias({2}), shorter({1}), matrix({1, 2});
    output.data()[0] = 20;
    output.data()[1] = 47;
    bias.data()[0] = -5;
    bias.data()[1] = 3;
    Tensor shared = output;
    add_bias(output, bias);
    if (output.data()[0] != 15 || output.data()[1] != 50)
        throw std::runtime_error("Expected [15, 50] after bias addition");
    add_bias(shared, shared);
    if (shared.data()[0] != 40 || shared.data()[1] != 94)
        throw std::runtime_error("Shared bias should double every element");
    expect_invalid([&] { add_bias(output, shorter); }, "Accepted mismatched bias length");
    expect_invalid([&] { add_bias(matrix, bias); }, "Accepted matrix output for bias");
    expect_invalid([&] { add_bias(output, matrix); }, "Accepted matrix bias");
}

void test_relu() {
    Tensor input({2, 3}), output({2, 3}), transposed({3, 2}), longer({7});
    const float values[] = {-2, 3, 0, 4, -5, 6};
    for (std::size_t i = 0; i < input.size(); ++i)
        input.data()[i] = values[i];
    relu(input, output);
    relu(input, input);
    for (std::size_t i = 0; i < input.size(); ++i) {
        const double expected = values[i] > 0 ? values[i] : 0.0;
        if (output.data()[i] != expected || input.data()[i] != expected)
            throw std::runtime_error("Incorrect ReLU result");
    }
    expect_invalid([&] { relu(input, longer); }, "Accepted different ReLU sizes");
    expect_invalid([&] { relu(input, transposed); }, "Accepted 2x3 input and 3x2 output");
}

void test_vector_views() {
    static_assert(!std::is_constructible_v<VectorView, Tensor&&>);
    static_assert(!std::is_constructible_v<MutableVectorView, const Tensor&>);
    Tensor owner({4}), matrix({2, 2});
    MutableVectorView writable(owner);
    VectorView borrowed = writable;
    writable(3) = 7;
    if (borrowed.size() != 4 || borrowed(3) != 7 || borrowed.data() != owner.data())
        throw std::runtime_error("Views did not share tensor storage");
    expect_invalid([] { VectorView(nullptr, 1); }, "Accepted null storage");
    expect_invalid([&] { MutableVectorView(owner.data(), 0); }, "Accepted empty range");
    expect_invalid([&] { VectorView view(matrix); }, "Accepted matrix as vector");
    expect_invalid([&] { MutableVectorView view(matrix); }, "Accepted writable matrix as vector");
    try {
        borrowed(4);
        throw std::runtime_error("Read past end of view");
    } catch (const std::out_of_range&) {
    }
    try {
        writable(4) = 0;
        throw std::runtime_error("Wrote past end of view");
    } catch (const std::out_of_range&) {
    }
}

void test_slices() {
    float buffer[] = {2, 3, 0, 0};
    const float values[] = {1, 2, 3, 4};
    MatrixView weights(values, 2, 2, 2);
    VectorView x(buffer, 2);
    MutableVectorView shifted(buffer + 1, 2);
    expect_invalid([&] { matvec(weights, x, shifted); }, "Accepted shifted matvec");
    expect_invalid([&] { relu(x, shifted); }, "Accepted shifted ReLU");
    expect_invalid([&] { add_bias(shifted, x); }, "Accepted shifted bias");
    expect_invalid([&] { relu(x, {buffer, 1}); }, "Accepted mismatched vector lengths");

    // Adjacent ranges are safe. Run all three kernels without owning tensors.
    MutableVectorView y(buffer + 2, 2);
    matvec(weights, x, y);
    const float bias[] = {-9, 1};
    add_bias(y, {bias, 2});
    relu(y, y);
    if (y(0) != 0 || y(1) != 19) throw std::runtime_error("Incorrect dense layer result");

    float padded[] = {2, 0, 0, 3, 0};
    MatrixView column(padded, 2, 1, 3);
    expect_invalid([&] { matvec(column, {buffer, 1}, {padded + 2, 2}); }, "Output overlaps the second weight row");
    matvec(column, {buffer, 1}, {padded + 1, 2});
    if (padded[1] != 4 || padded[2] != 6) throw std::runtime_error("Disjoint padding should be usable");
}

int main() try {
    test_vector_views();
    test_slices();
    test_padded_example();
    test_reference(1, 1, 1);
    test_reference(7, 3, 3);
    test_reference(5, 257, 260);
    test_reference(128, 784, 784);
    test_validation();
    test_bias();
    test_relu();
    return 0;
} catch (const std::exception& error) {
    std::cerr << error.what() << '\n';
    return 1;
}
