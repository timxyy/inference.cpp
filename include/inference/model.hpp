#pragma once

#include <cstddef>
#include <istream>
#include <vector>

namespace inference {
    struct Dense {
        std::size_t inputs, outputs;
        std::vector<float> weights; // Row-major [outputs, inputs]
        std::vector<float> bias;
    };

    using Model = std::vector<Dense>;
    Model load(std::istream& stream);

    namespace cpu {
        std::vector<float> forward(const Model& model, std::vector<float> input);
    }
}
