# inference.cpp

A C++17 library and command-line runner for small, fully connected neural networks
on the CPU. The engine loads FP32 weights from a text file, applies ReLU to the
hidden layers and returns raw output scores. It uses only the C++ standard library.

The [included XOR model](models/xor.txt) runs offline without any downloads.
The [two-week roadmap](ROADMAP.md#two-week-release-goal) targets a trained MNIST demo,
batched inference, CPU SIMD and multithreading on Mac and Windows.
See [progress](docs/PROGRESS.md) for what is implemented and verified.
See the [scalar matvec baseline](benchmarks/README.md) for timings and rerun commands.
The optional [MNIST training environment](training/README.md) is currently verified on Windows.

## Build and run on macOS

Use a native terminal with Apple's command line tools and CMake 3.21+.
Run from the project root. The C++ build needs neither Python nor a GPU.

```sh
uname -m
cmake -S . -B build-mac -G "Unix Makefiles" -DCMAKE_BUILD_TYPE=Release
cmake --build build-mac --parallel 2
ctest --test-dir build-mac --output-on-failure --no-tests=error
./build-mac/infer models/xor.txt 1 0
```

Expect the XOR prediction `1`. Native macOS verification is pending.
The [CPU compatibility workflow](.github/workflows/cpu-compatibility.yml) can be
run manually from GitHub Actions on Apple Silicon, Intel Mac and Windows.
It runs the C++ tests without downloading model weights or training packages.

## Build and run on Windows

Use PowerShell from the project root with CMake 3.21+ and Visual Studio 2022
with the Desktop development with C++ workload installed.

```powershell
cmake -S . -B build -G "Visual Studio 17 2022" -A x64
cmake --build build --config Release
ctest --test-dir build -C Release --output-on-failure
.\build\Release\infer.exe .\models\xor.txt 1 0
```

Expect five passing tests and a prediction of `1`. Change the inputs to `1 1` for `0`.
The model's two hidden neurons compute `max(0, a - b)` and `max(0, b - a)`.
Their sum is the absolute difference, which gives XOR for binary inputs.

## Load your own dense network

Save a whitespace-separated text file under `models/local/` (ignored by Git).
Pass its path followed by one number per input feature. The runner prints one
space-separated line of raw outputs.

1. Start with `mlp1`, the layer count, and the input width.
2. For each layer, write the output width, then one row of weights per output,
   then one bias per output. Each row has as many values as the layer has inputs.
3. Use ReLU for all hidden layers and a linear output. Each layer computes
   `W * x + b` before activation. See [xor.txt](models/xor.txt).

Limits are 64 layers, 65,536 features per layer, and 16,777,216 total weights and biases.

## Code map

See the [design decisions](docs/DECISIONS.md) for the reasoning behind the layout.

| File | Responsibility |
| --- | --- |
| [model.hpp](include/inference/model.hpp) | Model layout and public API |
| [model.cpp](src/model.cpp) | File parsing and validation |
| [cpu.cpp](src/cpu.cpp) | Forward pass and layer validation |
| [kernel.cpp](src/kernel.cpp) | Scalar matrix-vector multiplication, bias addition and ReLU |
| [main.cpp](src/main.cpp) | Command-line arguments and output |
| [test.cpp](tests/test.cpp) | Correctness and failure cases |
