#include "inference/model.hpp"

#include <algorithm>
#include <stdexcept>
#include <utility>

namespace inference::cpu {
    std::vector<float> forward(const Model& model, std::vector<float> input) {
        if (model.empty())
            throw std::invalid_argument("Empty model");
        for (const auto& layer : model) {
            if (layer.inputs == 0 || layer.outputs == 0 || input.size() != layer.inputs ||
                layer.bias.size() != layer.outputs ||
                layer.weights.size() / layer.inputs != layer.outputs ||
                layer.weights.size() % layer.inputs != 0)
                throw std::invalid_argument("Input or layer shape mismatch");

            std::vector<float> output(layer.outputs);
            for (std::size_t row = 0; row < layer.outputs; ++row) {
                float sum = layer.bias[row];
                for (std::size_t col = 0; col < layer.inputs; ++col)
                    sum += layer.weights[row * layer.inputs + col] * input[col];
                output[row] = &layer == &model.back() ? sum : std::max(sum, 0.0f);
            }
            input = std::move(output);
        }
        return input;
    }
}
