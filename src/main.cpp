#include "inference/model.hpp"

#include <cmath>
#include <fstream>
#include <iostream>
#include <stdexcept>
#include <string>
#include <utility>

int main(int argc, char** argv) {
    if (argc < 3) {
        std::cerr << "Usage: infer MODEL INPUT [INPUT ...]\n";
        return 2;
    }
    try {
        std::ifstream file(argv[1]);
        if (!file)
            throw std::runtime_error("Cannot open model file");
        const auto model = inference::load(file);
        std::vector<float> input;
        for (int i = 2; i < argc; ++i) {
            std::size_t end;
            float value = std::stof(argv[i], &end);
            if (argv[i][end] != '\0' || !std::isfinite(value))
                throw std::invalid_argument("Expected finite numeric input");
            input.push_back(value);
        }
        const auto output = inference::cpu::forward(model, std::move(input));
        for (std::size_t i = 0; i < output.size(); ++i)
            std::cout << (i ? " " : "") << output[i];
        std::cout << '\n';
    } catch (const std::exception& error) {
        std::cerr << "Error: " << error.what() << '\n';
        return 1;
    }
}
