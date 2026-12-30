#include <algorithm>
#include <array>
#include <chrono>
#include <cstddef>
#include <fstream>
#include <iomanip>
#include <iostream>
#include <stdexcept>
#include <vector>

namespace {
    struct Layout {
        std::size_t rows, cols, stride;
    };

    double row_sum(const float* data, Layout m) {
        double sum = 0;
        for (std::size_t r = 0; r < m.rows; ++r)
            for (std::size_t c = 0; c < m.cols; ++c)
                sum += data[r * m.stride + c];
        return sum;
    }

    double column_sum(const float* data, Layout m) {
        double sum = 0;
        for (std::size_t c = 0; c < m.cols; ++c)
            for (std::size_t r = 0; r < m.rows; ++r)
                sum += data[r * m.stride + c];
        return sum;
    }

    void benchmark(Layout m, std::ostream* csv) {
        // Small integer values make both summation orders exact in double.
        std::vector<float> data(m.rows * m.stride, -1);
        double expected = 0;
        for (std::size_t r = 0; r < m.rows; ++r) {
            for (std::size_t c = 0; c < m.cols; ++c) {
                const float value = static_cast<float>(1 + (r * m.cols + c) % 31);
                data[r * m.stride + c] = value;
                expected += value;
            }
        }

        using Clock = std::chrono::steady_clock;
        auto measure = [&](double (*sum)(const float*, Layout)) {
            const auto start = Clock::now();
            const double result = sum(data.data(), m);
            const auto end = Clock::now();
            if (result != expected) throw std::runtime_error("Incorrect sum");
            return std::chrono::duration<double, std::micro>(end - start).count();
        };

        std::array<double, 100> row{}, column{};
        // Alternate which traversal runs first, including during warmup.
        for (int i = -10; i < 100; ++i) {
            const bool rows_first = i % 2 == 0;
            const double first = measure(rows_first ? row_sum : column_sum);
            const double second = measure(rows_first ? column_sum : row_sum);
            if (i < 0) continue;
            row[i] = rows_first ? first : second;
            column[i] = rows_first ? second : first;
        }
        if (csv)
            for (std::size_t i = 0; i < row.size(); ++i)
                *csv << m.rows << ',' << m.cols << ',' << m.stride << ',' << i + 1 << ',' << row[i] << ',' << column[i]
                     << '\n';
        std::sort(row.begin(), row.end());
        std::sort(column.begin(), column.end());
        const double r = (row[49] + row[50]) / 2;
        const double c = (column[49] + column[50]) / 2;
        std::cout << m.rows << 'x' << m.cols << " stride " << m.stride << " median us " << r << " / " << c << " p95 us "
                  << row[94] << " / " << column[94] << " column/row " << c / r << "x\n";
    }
}

int main(int argc, char** argv) try {
    if (argc > 2) throw std::invalid_argument("Usage: traversal_bench [samples.csv]");
    std::ofstream csv;
    if (argc == 2) {
        csv.exceptions(std::ios::failbit | std::ios::badbit);
        csv.open(argv[1]);
        csv << "rows,cols,stride,trial,row_us,column_us\n" << std::setprecision(12);
    }
    std::cout << std::fixed << std::setprecision(2);
    const Layout cases[] = {{64, 64, 64},       {127, 131, 131},    {512, 512, 512},    {509, 513, 513},
                            {2047, 2047, 2047}, {2048, 2048, 2048}, {2048, 2048, 2049}, {2048, 2048, 2064},
                            {2049, 2049, 2049}, {2039, 2053, 2053}};
    for (auto layout : cases)
        benchmark(layout, argc == 2 ? &csv : nullptr);
    if (csv.is_open()) csv.close();
    return 0;
} catch (const std::exception& error) {
    std::cerr << error.what() << '\n';
    return 1;
}
