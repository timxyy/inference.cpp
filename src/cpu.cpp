#include "inference/model.hpp"
#include "inference/kernel.hpp"

#include <algorithm>
#include <stdexcept>
#include <utility>

namespace inference::cpu {
    std::vector<float> forward(const Model& model, std::vector<float> input) {
        if (model.empty()) throw std::invalid_argument("Empty model"); // Ensure non-empty model

        // Calculating max buffer sizes
        std::size_t size_a = input.size();
        std::size_t size_b = 0;
        std::size_t expected_inputs = input.size();

        for (std::size_t i = 0; i < model.size(); ++i) {
            const Dense& layer = model[i];

            if (layer.inputs == 0 || layer.outputs == 0 || expected_inputs != layer.inputs ||
                layer.bias.size() != layer.outputs || layer.weights.size() / layer.inputs != layer.outputs ||
                layer.weights.size() % layer.inputs != 0)
                throw std::invalid_argument("Input or layer shape mismatch");

            if (i % 2 == 1) size_a = std::max(size_a, layer.outputs);
            else size_b = std::max(size_b, layer.outputs);
            expected_inputs = layer.outputs;
        }

        // Allocating buffers
        std::vector<float> buffer_a = std::move(input);
        buffer_a.resize(size_a);
        std::vector<float> buffer_b(size_b);

        // Hot loop
        for (std::size_t i = 0; i < model.size(); ++i) {
            // Create aliases
            const Dense& layer = model[i];
            auto& in = i % 2 == 0 ? buffer_a : buffer_b;
            auto& out = i % 2 == 1 ? buffer_a : buffer_b;
            
            // Create non-copying views of weights and biases
            MatrixView weights(layer.weights.data(), layer.outputs, layer.inputs, layer.inputs);
            VectorView bias(layer.bias.data(), layer.bias.size());
            // Create non-copying views of input and output
            VectorView activations(in.data(), layer.inputs);
            MutableVectorView result(out.data(), layer.outputs);

            // Perform operations
            matvec(weights, activations, result);
            add_bias(result, bias);
            if (&layer != &model.back()) relu(result, result);
        }
        auto& output = model.size() % 2 == 0 ? buffer_a : buffer_b;
        output.resize(model.back().outputs);
        return std::move(output);
    }
}
