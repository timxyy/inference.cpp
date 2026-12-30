#include "inference/kernel.hpp"

#include <algorithm>
#include <array>
#include <chrono>
#include <cmath>
#include <fstream>
#include <iomanip>
#include <iostream>
#include <random>
#include <stdexcept>
#include <vector>

namespace {
    using Clock = std::chrono::steady_clock;
    constexpr int warmups = 10;
    constexpr int trials = 100;

    void benchmark(std::size_t n, std::ostream* samples) {
        std::vector<float> weights(n * n), input(n), output(n);
        std::mt19937 rng(42);
        auto next = [&] { return static_cast<float>(rng() / 4294967296.0 - 0.5); };
        std::generate(weights.begin(), weights.end(), next);
        std::generate(input.begin(), input.end(), next);

        inference::MatrixView matrix(weights.data(), n, n, n);
        inference::VectorView x(input.data(), n);
        inference::MutableVectorView y(output.data(), n);
        std::vector<double> reference(n);
        for (std::size_t row = 0; row < n; ++row)
            for (std::size_t col = 0; col < n; ++col)
                reference[row] += static_cast<double>(weights[row * n + col]) * input[col];

        for (int i = 0; i < warmups; ++i)
            inference::cpu::matvec(matrix, x, y);

        std::array<double, trials> us{};
        for (double& elapsed : us) {
            const auto start = Clock::now();
            inference::cpu::matvec(matrix, x, y);
            const auto stop = Clock::now();
            elapsed = std::chrono::duration<double, std::micro>(stop - start).count();

            // Checking every result outside the timer also keeps each call observable.
            for (std::size_t row = 0; row < n; ++row) {
                const double expected = reference[row];
                if (!std::isfinite(output[row]) || std::abs(output[row] - expected) > 1e-4 + 1e-4 * std::abs(expected))
                    throw std::runtime_error("matvec failed the double-precision comparison");
            }
        }

        if (samples)
            for (int i = 0; i < trials; ++i)
                *samples << n << ',' << i + 1 << ',' << us[i] << '\n';
        std::sort(us.begin(), us.end());
        const double median = (us[49] + us[50]) / 2;
        const double p95 = us[94]; // Nearest rank for 100 samples.
        const double gflops = 2.0 * n * n / (median * 1000);
        std::cout << n << "x" << n << "   median " << median << " us   p95 " << p95 << " us   " << gflops
                  << " GFLOP/s\n";
    }
}

int main(int argc, char** argv) try {
    if (argc > 2) throw std::invalid_argument("Usage: matvec_bench [samples.csv]");
    std::ofstream samples;
    if (argc == 2) {
        samples.exceptions(std::ios::failbit | std::ios::badbit);
        samples.open(argv[1]);
        samples << "width,trial,microseconds\n" << std::setprecision(12);
    }
    std::cout << BUILD_INFO << " | scalar FP32 | 1 thread | " << warmups << " warmups | " << trials << " samples\n"
              << std::fixed << std::setprecision(3);
    for (auto n : {128, 512, 2048})
        benchmark(n, argc == 2 ? &samples : nullptr);
    if (samples.is_open()) samples.close();
    return 0;
} catch (const std::exception& error) {
    std::cerr << error.what() << '\n';
    return 1;
}
