#include "inference/model.hpp"

#include <fstream>
#include <iostream>
#include <sstream>
#include <stdexcept>

void check(bool ok, const char* message) {
    if (!ok) throw std::runtime_error(message);
}

void test_buffer_reuse() {
    // Each neuron copies one input cyclically. The widths force both buffers
    // to grow beyond their first use, then return a shorter active prefix.
    inference::Model model;
    const auto append = [&](std::size_t inputs, std::size_t outputs) {
        inference::Dense layer{inputs, outputs, std::vector<float>(inputs * outputs), std::vector<float>(outputs)};
        for (std::size_t row = 0; row < outputs; ++row)
            layer.weights[row * inputs + row % inputs] = 1;
        model.push_back(layer);
    };
    append(4, 8);
    append(8, 2);
    append(2, 16);
    append(16, 3);
    const std::vector<float> input{1, 2, 3, 4};
    check(inference::cpu::forward(model, input) == std::vector<float>{1, 2, 1}, "Incorrect buffer A result");
    append(3, 5);
    check(inference::cpu::forward(model, input) == std::vector<float>{1, 2, 1, 1, 2}, "Incorrect buffer B result");
    append(5, 7);
    check(inference::cpu::forward(model, input) == std::vector<float>{1, 2, 1, 1, 2, 1, 2}, "Buffer A failed to grow");

    append(4, 1); // The layer is valid alone, but the previous layer outputs seven values.
    try {
        inference::cpu::forward(model, input);
    } catch (const std::invalid_argument&) {
        return;
    }
    throw std::runtime_error("Accepted incompatible adjacent layers");
}

int main(int argc, char** argv) try {
    test_buffer_reuse();
    check(argc == 2, "Missing fixture");
    std::ifstream file(argv[1]);
    auto model = inference::load(file);
    for (int a : {0, 1})
        for (int b : {0, 1})
            check(inference::cpu::forward(model, {float(a), float(b)}) == std::vector<float>{float(a ^ b)},
                  "Incorrect XOR");

    std::istringstream linear("mlp1 1 1 2 2 -3 1 2");
    check(inference::cpu::forward(inference::load(linear), {2}) == std::vector<float>{5, -4},
          "Incorrect bias or final activation");

    // 2 -> 3 -> 1. Hidden bias changes [2, -1, 1] to [-1, 3, 2].
    // ReLU gives [0, 3, 2], then the linear output is -6 + 2 - 1.
    const inference::Model dense{{2, 3, {1, 0, 0, 1, 1, 1}, {-3, 4, 1}}, {3, 1, {1, -2, 1}, {-1}}};
    check(inference::cpu::forward(dense, {2, -1}) == std::vector<float>{-5},
          "Incorrect hidden bias, activation order or final score");
    try {
        inference::cpu::forward(model, {1});
        return 1;
    } catch (const std::invalid_argument&) {
    }

    for (auto text : {"bad", "mlp1 0 2", "mlp1 1 -2", "mlp1 1 2 1 1", "mlp1 1 65536 65536", "mlp1 1 1 1 1 0 extra"}) {
        std::istringstream stream(text);
        try {
            inference::load(stream);
            std::cerr << "Accepted invalid model " << text << '\n';
            return 1;
        } catch (const std::runtime_error&) {
        }
    }
    return 0;
} catch (const std::exception& error) {
    std::cerr << error.what() << '\n';
    return 1;
}
