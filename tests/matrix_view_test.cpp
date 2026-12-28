#include "inference/matrix_view.hpp"
#include "inference/tensor.hpp"

#include <iostream>
#include <limits>
#include <stdexcept>

using inference::MatrixView;

void check(bool condition, const char* message) {
    if (!condition) throw std::runtime_error(message);
}

// Only the expected exception counts as success. Other failures reach main().
template<class Exception, class Action>
void expect_throw(Action action, const char* message) {
    try {
        action();
    } catch (const Exception&) {
        return;
    }
    throw std::runtime_error(message);
}

void test_padded_rows() {
    // The fourth float in each row is padding, outside the logical matrix.
    float storage[] = {1, 2, 3, -99,
                       4, 5, 6, -99};
    const MatrixView view(storage, 2, 3, 4);
    check(view.rows() == 2 && view.cols() == 3 && view.stride() == 4,
          "Incorrect view dimensions or stride");
    check(view(0, 0) == 1 && view(0, 2) == 3, "Incorrect first row");
    check(view(1, 0) == 4 && view(1, 2) == 6, "Incorrect padded row");

    expect_throw<std::out_of_range>([&] { view(0, 3); }, "Accepted padding as a column");
    expect_throw<std::out_of_range>([&] { view(2, 0); }, "Accepted row past end");
}

void test_submatrix() {
    inference::Tensor owner({4, 4});
    for (std::size_t i = 0; i < owner.size(); ++i)
        owner.data()[i] = static_cast<float>(i + 1);

    const MatrixView full(owner.data(), 4, 4, 4);
    check(full(3, 3) == 16, "Incorrect last element of packed matrix");

    // Start at (1, 1) and keep the original distance between row starts.
    const MatrixView center(owner.data() + 5, 2, 2, 4);
    check(center.data() == owner.data() + 5, "Incorrect starting pointer");
    check(center(0, 0) == 6 && center(0, 1) == 7 &&
          center(1, 0) == 10 && center(1, 1) == 11, "Incorrect center block");

    owner.data()[10] = 42;
    check(center(1, 1) == 42 && full(2, 2) == 42, "Views did not share storage");
}

void test_invalid_layouts() {
    float data[4]{};
    expect_throw<std::invalid_argument>([] { MatrixView(nullptr, 1, 1, 1); }, "Accepted null");
    expect_throw<std::invalid_argument>([&] { MatrixView(data, 0, 1, 1); }, "Accepted zero rows");
    expect_throw<std::invalid_argument>([&] { MatrixView(data, 1, 0, 0); }, "Accepted zero columns");
    expect_throw<std::invalid_argument>([&] { MatrixView(data, 2, 2, 1); }, "Accepted short stride");

    // Check arithmetic in the constructor without accessing any large offset.
    const auto max = std::numeric_limits<std::size_t>::max();
    expect_throw<std::overflow_error>([&] { MatrixView(data, 3, 1, max / 2 + 1); },
                                      "Row offset multiplication overflowed");
    expect_throw<std::overflow_error>([&] { MatrixView(data, 2, 2, max); },
                                      "Last column addition overflowed");
    check(MatrixView(data, 1, 1, max)(0, 0) == 0, "Single row needs no stride step");
}

int main() try {
    test_padded_rows();
    test_submatrix();
    test_invalid_layouts();
    std::cout << "All matrix view tests passed\n";
    return 0;
} catch (const std::exception& error) {
    std::cerr << "Matrix view test failed: " << error.what() << '\n';
    return 1;
}
