#include "inference/model.hpp"

#include <cmath>
#include <stdexcept>
#include <string>
#include <utility>

namespace inference {
    namespace {
        std::size_t read_size(std::istream& stream, long long limit) {
            long long value;
            if (!(stream >> value) || value <= 0 || value > limit)
                throw std::runtime_error("Invalid layer count or dimension");
            return static_cast<std::size_t>(value);
        }

        void read_values(std::istream& stream, std::vector<float>& values) {
            for (float& value : values)
                if (!(stream >> value) || !std::isfinite(value))
                    throw std::runtime_error("Missing or invalid model parameter");
        }
    }

    Model load(std::istream& stream) {
        std::string magic;
        if (!(stream >> magic) || magic != "mlp1")
            throw std::runtime_error("Expected mlp1 model");

        const auto count = read_size(stream, 64);
        auto inputs = read_size(stream, 65536);
        std::size_t remaining = 16 * 1024 * 1024;
        Model model;
        for (std::size_t i = 0; i < count; ++i) {
            const auto outputs = read_size(stream, 65536);
            if (outputs > remaining / (inputs + 1))
                throw std::runtime_error("Model exceeds parameter limit");
            remaining -= outputs * (inputs + 1);
            Dense layer{inputs, outputs, {}, {}};
            layer.weights.resize(inputs * outputs);
            layer.bias.resize(outputs);
            read_values(stream, layer.weights);
            read_values(stream, layer.bias);
            model.push_back(std::move(layer));
            inputs = outputs;
        }
        stream >> std::ws;
        if (!stream.eof() || stream.bad())
            throw std::runtime_error("Unexpected data after model");
        return model;
    }
}
