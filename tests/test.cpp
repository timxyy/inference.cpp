#include "inference/model.hpp"

#include <fstream>
#include <iostream>
#include <sstream>
#include <stdexcept>

void check(bool ok, const char* message) {
    if (!ok) throw std::runtime_error(message);
}

int main(int argc, char** argv) try {
    check(argc == 2, "Missing fixture");
    std::ifstream file(argv[1]);
    auto model = inference::load(file);
    for (int a : {0, 1})
        for (int b : {0, 1})
            check(inference::cpu::forward(model, {float(a), float(b)}) ==
                  std::vector<float>{float(a ^ b)}, "Incorrect XOR");

    std::istringstream linear("mlp1 1 1 2 2 -3 1 2");
    check(inference::cpu::forward(inference::load(linear), {2}) ==
          std::vector<float>{5, -4}, "Incorrect bias or final activation");
    try {
        inference::cpu::forward(model, {1});
        return 1;
    } catch (const std::invalid_argument&) {}

    for (auto text : {"bad", "mlp1 0 2", "mlp1 1 -2", "mlp1 1 2 1 1",
                      "mlp1 1 65536 65536", "mlp1 1 1 1 1 0 extra"}) {
        std::istringstream stream(text);
        try {
            inference::load(stream);
            std::cerr << "Accepted invalid model " << text << '\n';
            return 1;
        } catch (const std::runtime_error&) {}
    }
    return 0;
} catch (const std::exception& error) {
    std::cerr << error.what() << '\n';
    return 1;
}
