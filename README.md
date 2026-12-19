# Parallel Histogram Equalization

A C++ implementation and performance comparison of grayscale histogram equalization using three approaches:

- **Sequential** — single-threaded reference implementation.
- **OpenMP** — shared-memory parallel implementation.
- **MPI** — distributed-memory implementation using MPI collectives.

The program runs all three implementations on the same input image, checks that their output pixel arrays are identical, and records timing and speedup information. A non-interactive benchmark script repeats configurations and generates CSV files for analysis.

## Repository structure

```text
.
├── Data/
│   └── Input/
│       ├── image.png
│       └── Benchmark/
│           ├── large.png
│           └── xlarge.png
├── results/
│   └── benchmark/
│       ├── summary.csv
│       └── raw_results.csv
├── scripts/
│   └── benchmark.sh
├── main.cpp
├── stb_image.h
└── stb_image_write.h
```

Generated images, temporary comparison files, and per-run logs are written under `Data/Output/`. That directory is ignored by Git; the report-ready benchmark CSVs are retained under `results/benchmark/`.

## Requirements

- A C++17 compiler.
- OpenMP support.
- An MPI implementation providing `mpic++` and `mpirun` (tested with OpenMPI).
- Python 3 for benchmark aggregation and validation.
- Bash.

### Build on macOS / Apple Silicon

On the tested Apple Silicon setup with Homebrew GCC and OpenMPI, use GCC as the MPI wrapper's underlying compiler so OpenMP is enabled:

```bash
mkdir -p build
OMPI_CXX=g++-16 mpic++ -std=c++17 -O2 -fopenmp main.cpp -o build/histogram
```

If your GCC executable has a different name, replace `g++-16` with the installed OpenMP-capable compiler. On other platforms, use the corresponding MPI compiler wrapper and OpenMP flags.

## Run all implementations once

Run from the repository root:

```bash
mpirun -np 1 ./build/histogram --benchmark Data/Input/image.png 4
```

Arguments:

1. `-np 1`: MPI process count for this combined run. Increase it to test MPI parallelism.
2. `--benchmark`: selects the non-interactive run-all mode.
3. Input image path.
4. Requested OpenMP thread count.

The program executes Sequential, OpenMP, and MPI against the same source image. It compares each output pixel array with the sequential result and writes output PNGs and a one-run comparison CSV under `Data/Output/`.

Example with four MPI processes and four OpenMP threads:

```bash
mpirun --oversubscribe -np 4 ./build/histogram --benchmark Data/Input/image.png 4
```

## Run the benchmark suite

The benchmark script runs OpenMP and MPI configurations for each configured image, performs optional warm-ups, validates each run, and aggregates the measured repetitions.

```bash
RUNS=10 bash scripts/benchmark.sh
```

Default settings:

| Setting | Default |
|---|---|
| Images | `image.png`, `large.png`, `xlarge.png` |
| OpenMP threads | 1, 2, 4, 8 |
| MPI processes | 1, 2, 4, 8 |
| Measured repetitions | 5 |
| Warm-up repetitions | 1 |

Override settings with environment variables:

```bash
RUNS=10 WARMUPS=1 THREADS="1 2 4 8" PROCESSES="1 2 4 8" bash scripts/benchmark.sh
```

You can also override the executable, input images, and output root:

```bash
BINARY=build/histogram \
IMAGES="Data/Input/image.png Data/Input/Benchmark/large.png" \
RESULTS_DIR=Data/Output/Benchmark \
RUNS=10 bash scripts/benchmark.sh
```

Each invocation creates a uniquely named run directory under `Data/Output/Benchmark/`, containing:

- `summary.csv` — aggregated statistics for each image, implementation, and worker count.
- `raw_results.csv` — every measured run, including its sequential baseline and correctness result.
- `raw/` — individual comparison CSVs and execution logs for traceability.

The script stops if an execution fails, a CSV is missing or invalid, an output differs from the sequential reference, or a configuration does not contain the expected number of measured repetitions.

## Algorithm overview

1. Load the input image and convert each pixel to grayscale using the arithmetic mean of its red, green, and blue channels.
2. Build a 256-bin histogram of grayscale intensities (0–255).
3. Compute the cumulative distribution and construct a lookup table using `LUT[i] = floor(CDF[i] × 255)`.
4. Replace each pixel intensity with its lookup-table value.

### Parallel approaches

- **Sequential:** builds the histogram, lookup table, and equalized image in one thread.
- **OpenMP:** builds per-thread private histograms, combines them by intensity, then parallelizes the pixel transformation.
- **MPI:** distributes pixels with `MPI_Scatterv`, reduces local histograms with `MPI_Reduce`, broadcasts the lookup table with `MPI_Bcast`, and gathers transformed pixels with `MPI_Gatherv`.

## Correctness and performance metrics

Correctness is checked by exact equality of the output pixel arrays. The benchmark records:

- **Execution time (ms):** measured duration of the implementation.
- **Speedup:** sequential baseline time divided by parallel execution time.
- **Efficiency:** speedup divided by the number of workers.
- **Mean, median, standard deviation, minimum, and maximum:** statistics across measured repetitions.

The summary uses the median parallel time and median sequential baseline time for speedup. The raw CSV preserves individual measurements.

## Recorded benchmark results

The committed dataset contains 10 measured repetitions for each of 24 configurations: three image sizes, two parallel approaches, and four worker counts. All 240 measured parallel runs passed the exact-output correctness check.

| Input | Dimensions | Pixels | Best OpenMP configuration (median) | Best MPI configuration (median) |
|---|---:|---:|---|---|
| image | 551 × 556 | 306,356 | 4 threads: 0.447 ms (1.62×) | 1 process: 0.898 ms (0.82×) |
| large | 1000 × 1000 | 1,000,000 | 4 threads: 1.166 ms (2.08×) | 1 process: 2.907 ms (0.83×) |
| xlarge | 2000 × 2000 | 4,000,000 | 8 threads: 3.145 ms (3.26×) | 4 processes: 8.225 ms (1.36×) |

### Interpretation

- OpenMP provides the strongest performance on the tested machine. Its best configuration improves with image size; the largest image achieves a 3.26× median speedup with eight threads.
- MPI is slower than the sequential baseline for the medium and large images in these measurements. The largest image benefits from four MPI processes, reaching a 1.36× median speedup.
- MPI with eight processes showed substantial timing variability, including unusually high measurements. The raw observations are retained; medians are reported as representative timings rather than deleting outliers.

**Experimental limitation:** measurements were collected on one Apple M1 machine. MPI therefore measures multiple local processes and local communication overhead, not execution across a networked cluster. Results should not be generalized to a multi-node environment.

## Benchmark data

- [Aggregated results](results/benchmark/summary.csv)
- [Raw measurements](results/benchmark/raw_results.csv)
