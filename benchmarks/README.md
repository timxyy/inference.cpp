# Scalar FP32 matvec baseline

Windows x64 Release, Intel Core i5-11400F @ 2.60 GHz, MSVC 19.31.31105.0,
one application thread. [Raw samples](baseline.csv) from one run.

| Matrix | Weight storage | Median (µs) | p95 (µs) | Median GFLOP/s |
| --- | ---: | ---: | ---: | ---: |
| 128 × 128 | 64 KiB | 25.20 | 28.80 | 1.300 |
| 512 × 512 | 1 MiB | 382.90 | 573.30 | 1.369 |
| 2048 × 2048 | 16 MiB | 6924.75 | 8976.90 | 1.211 |

## Reproduce from the project root

~~~powershell
cmake -S . -B build -G "Visual Studio 17 2022" -A x64
cmake --build build --config Release --target matvec_bench
.\build\Release\matvec_bench.exe build\run.csv
~~~

Omit the CSV path to print only the summary. Supplying a path replaces that file.

The [benchmark](matvec.cpp) uses seed 42 and reuses the same packed matrix and
vectors across 10 warmups and 100 timed calls per width. The steady clock measures
the public matvec call including its validation. Setup, allocations, reference
computation, output checks and file writes are outside the timed interval.
Every measured output passed the [roadmap tolerance](../ROADMAP.md) against
FP64 accumulation.

Median averages the 50th and 51st sorted samples. The 95th sample gives p95.
Throughput counts one multiply and one add per weight, divided by median
seconds and 1 billion. This measures one kernel. It cannot quantify the effect
of forward-pass buffer reuse or isolate cache effects.

## Traversal order and row spacing

The [traversal experiment](traversal.cpp) sums a row-major array of FP32
values using a double accumulator in both orders. Each layout gets 10 warmups
and 100 timed passes per order, alternating which goes first. Both sums passed
an exact check after every pass. Same machine and Release settings as above.
[Paired timings in microseconds](traversal.csv) include all ten layouts.

| Logical shape | Stride in floats | Row median (µs) | Column median (µs) | Column / row |
| --- | ---: | ---: | ---: | ---: |
| 64 × 64 | 64 | 3.95 | 4.00 | 1.01× |
| 127 × 131 | 131 | 16.10 | 16.80 | 1.04× |
| 512 × 512 | 512 | 251.80 | 315.05 | 1.25× |
| 509 × 513 | 513 | 256.70 | 264.95 | 1.03× |
| 2047 × 2047 | 2047 | 4789.20 | 10722.90 | 2.24× |
| 2048 × 2048 | 2048 | 4642.45 | 30269.50 | 6.52× |
| 2048 × 2048 | 2049 | 4449.65 | 9268.30 | 2.08× |
| 2048 × 2048 | 2064 | 4923.25 | 13284.75 | 2.70× |
| 2049 × 2049 | 2049 | 4643.60 | 9904.80 | 2.13× |
| 2039 × 2053 | 2053 | 4829.70 | 14629.05 | 3.03× |

For the same 2048² values, adding one unused float per row reduced median
column time from 30.27 ms to 9.27 ms. Row traversal uses adjacent floats
immediately. Column traversal steps 8192 bytes at stride 2048, touching 2048
distinct lines before returning to the first row. A regular power-of-two step
can concentrate accesses in a few cache sets. The timings show sensitivity
to spacing, but do not isolate cache conflicts, TLB effects or prefetching.

~~~powershell
cmake --build build --config Release --target traversal_bench
.\build\Release\traversal_bench.exe build\traversal-run.csv
~~~
