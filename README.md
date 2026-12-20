# Histogram Equalization: Sequential, OpenMP and MPI

This project implements grayscale **histogram equalization** in three ways, so their run times can be compared:

| File | Approach | Parallelism |
|---|---|---|
| `sequential.cpp` | Plain C++ | None (baseline) |
| `openMP.cpp` | Shared memory | Threads on one machine (OpenMP) |
| `MPI.cpp` | Distributed memory | Separate processes that exchange messages (MPI) |

Images are read and written with the single-header libraries `stb_image.h` and `stb_image_write.h`, which are included in the project.

## What the algorithm does

All three programs follow the same steps:

1. **Load the image** and convert each pixel to grayscale: `(R + G + B) / 3`.
2. **Histogram:** count how many pixels have each intensity from 0 to 255.
3. **Probability:** divide each count by the total number of pixels.
4. **CDF:** take the running sum of the probabilities.
5. **Lookup table (LUT):** `new_value = floor(CDF[value] * 255)`.
6. **Remap** every pixel through the LUT and save the result as a grayscale PNG.

The result spreads the intensities over the full 0–255 range, which increases contrast.

## How each version works

### `sequential.cpp`
Runs every step in one loop on one core. This is the reference for correctness and the baseline for speedup.

- **Timing:** steps 2–6 only, with `std::chrono`. Loading and saving the image are not timed.

### `openMP.cpp`
Splits the pixel loops across threads on one machine.

- **Histogram:** each thread counts its share of the pixels into its own private histogram, so threads never write to the same counter. The private histograms are then added together in parallel, one intensity per loop iteration.
- **Probability, CDF and LUT:** these stay sequential, because they only loop over 256 values.
- **Remap:** each thread applies the LUT to its share of the pixels (`#pragma omp parallel for`).
- **Timing:** the equalization only, with `omp_get_wtime()`.

### `MPI.cpp`
Splits the image across separate processes. Rank 0 is the coordinator.

1. **Rank 0** loads the image and works out how many pixels each process gets. When the pixels don't divide evenly, the first ranks get one extra.
2. **`MPI_Scatterv`** sends each process its piece of the image.
3. **Every process** builds a histogram of its own piece.
4. **`MPI_Reduce`** (sum) adds the local histograms into one global histogram on rank 0.
5. **Rank 0** computes the CDF and the LUT.
6. **`MPI_Bcast`** sends the LUT to every process.
7. **Every process** remaps its own pixels.
8. **`MPI_Gatherv`** collects the pieces back on rank 0, which saves the image.

- **Timing:** from after loading to after gathering, with `MPI_Wtime()` between two `MPI_Barrier` calls. This includes the communication time. Only rank 0 prints it.

## Test images

| File in `Data/Input/` | Size | Pixels |
|---|---|---|
| `test.jpg` | 227 × 222 | ~50K |
| `medium.png` | 551 × 556 | ~306K |
| `large.png` | 1000 × 1000 | 1M |
| `xlarge.png` | 2000 × 2000 | 4M |

All three programs use `Data/Input/test.jpg` by default. To use another image, pass its path as the first argument.

## Requirements

| | macOS | Linux (Ubuntu/Debian) | Windows |
|---|---|---|---|
| C++ compiler | Xcode Command Line Tools (`xcode-select --install`) | `sudo apt install g++` | Visual Studio 2019 or newer, with the **Desktop development with C++** workload |
| OpenMP | `brew install libomp` | Included with g++ | Included with Visual Studio |
| MPI | `brew install open-mpi` | `sudo apt install openmpi-bin libopenmpi-dev` | [Microsoft MPI](https://learn.microsoft.com/en-us/message-passing-interface/microsoft-mpi): install **both** `msmpisetup.exe` (runtime) and `msmpisdk.msi` (SDK) |

All three programs need **C++17 or newer**, because they use `std::filesystem`. Compilers that default to an older standard fail with errors like `expected namespace name`, so always pass `-std=c++17` (or `/std:c++17` on Windows).

**Always run the programs from the project root**, the folder that contains `Data/`. The codes look for `Data/Input/` and write to `Data/Output/` relative to the current folder. If you run them from anywhere else, you get `Failed to load image`.

## Build and run on macOS / Linux

### Build
From the project root:
```bash
mkdir -p build Data/Output

# Sequential
clang++ -std=c++17 -O2 sequential.cpp -o build/sequential      # macOS
g++     -std=c++17 -O2 sequential.cpp -o build/sequential      # Linux

# OpenMP (macOS: Apple's clang has no built-in OpenMP, so point it at Homebrew's libomp)
clang++ -std=c++17 -O2 -Xpreprocessor -fopenmp -I/opt/homebrew/opt/libomp/include \
  openMP.cpp -L/opt/homebrew/opt/libomp/lib -lomp -o build/openmp                  # macOS
g++ -std=c++17 -O2 -fopenmp openMP.cpp -o build/openmp                               # Linux

# MPI (mpicxx adds the MPI include and library flags for you)
mpicxx -std=c++17 -O2 MPI.cpp -o build/mpi
```
On Intel Macs, Homebrew is in `/usr/local` instead, so replace `/opt/homebrew/opt/libomp` with `/usr/local/opt/libomp`.

### Run
```bash
# Sequential
./build/sequential                          # uses Data/Input/test.jpg
./build/sequential Data/Input/medium.png    # uses another image

# OpenMP: set the number of threads with OMP_NUM_THREADS (default: all cores)
OMP_NUM_THREADS=4 ./build/openmp
OMP_NUM_THREADS=8 ./build/openmp Data/Input/xlarge.png
OMP_NUM_THREADS=2 ./build/openmp Data/Input/large.png Data/Output/my_result.png   # custom output path

# MPI: set the number of processes with -np
mpirun -np 4 ./build/mpi
mpirun -np 8 ./build/mpi Data/Input/xlarge.png
```
If `-np` is larger than your number of cores, Open MPI refuses to start. Add `--oversubscribe` to allow it, but expect slower times.

## Build and run on Windows

Use the **Developer Command Prompt for VS** (search for it in the Start menu). It sets up the `cl` compiler. Then `cd` to the project root.

### Build
```bat
if not exist build mkdir build
if not exist Data\Output mkdir Data\Output

:: Sequential
cl /std:c++17 /O2 /EHsc sequential.cpp /Fe:build\sequential.exe

:: OpenMP (/openmp turns on Visual Studio's built-in OpenMP)
cl /std:c++17 /O2 /EHsc /openmp openMP.cpp /Fe:build\openmp.exe

:: MPI (the MS-MPI SDK installer sets MSMPI_INC and MSMPI_LIB64)
cl /std:c++17 /O2 /EHsc /I"%MSMPI_INC%" MPI.cpp /Fe:build\mpi.exe /link /LIBPATH:"%MSMPI_LIB64%" msmpi.lib
```
- If you get `fatal error C1083: Cannot open include file: 'mpi.h'`, the MS-MPI SDK isn't installed, or the prompt was opened before it was installed. Install the SDK, then open a new prompt.
- `cl` creates `.obj` files in the current folder. You can delete them after building.

### Run
```bat
:: Sequential
build\sequential.exe
build\sequential.exe Data\Input\medium.png

:: OpenMP: set the number of threads with OMP_NUM_THREADS
set OMP_NUM_THREADS=4
build\openmp.exe
build\openmp.exe Data\Input\xlarge.png
build\openmp.exe Data\Input\large.png Data\Output\my_result.png

:: MPI: set the number of processes with -n
mpiexec -n 4 build\mpi.exe
mpiexec -n 8 build\mpi.exe Data\Input\xlarge.png
```
In PowerShell instead of the Command Prompt, set the thread count with `$env:OMP_NUM_THREADS=4` and start programs with `.\build\openmp.exe`.

**Alternative:** with WSL (Windows Subsystem for Linux), you can follow the Linux instructions above inside an Ubuntu terminal.

## Output files

| Program | Output |
|---|---|
| Sequential | `Data/Output/outputRes1.png` |
| OpenMP | `Data/Output/openmp_output.png`, or the path given as the second argument |
| MPI | `Data/Output/MPI_RES1.png` |

Each program also prints its run time in milliseconds.

## Comparing performance

Run all three on the same image with different thread and process counts.

macOS / Linux:
```bash
IMG=Data/Input/xlarge.png
./build/sequential $IMG
for t in 1 2 4 8; do OMP_NUM_THREADS=$t ./build/openmp $IMG; done
for p in 1 2 4 8; do mpirun -np $p ./build/mpi $IMG; done
```

Windows (Command Prompt):
```bat
set IMG=Data\Input\xlarge.png
build\sequential.exe %IMG%
for %t in (1 2 4 8) do (set OMP_NUM_THREADS=%t& build\openmp.exe %IMG%)
for %p in (1 2 4 8) do mpiexec -n %p build\mpi.exe %IMG%
```
(Inside a `.bat` file, write `%%t` and `%%p` instead of `%t` and `%p`.)

- **Speedup** = sequential time ÷ parallel time.
- **Use the larger images.** On `test.jpg` (~50K pixels) the work takes well under a millisecond. At that size, the cost of starting threads (OpenMP) or sending data between processes (MPI) can be larger than the time saved, so the parallel versions may look slower than the sequential one.
- **MPI's time includes communication** (scatter, reduce, broadcast and gather). The other two versions time computation only.

## Project layout

```
.
├── sequential.cpp       # baseline implementation
├── openMP.cpp           # OpenMP (threads) implementation
├── MPI.cpp              # MPI (processes) implementation
├── stb_image.h          # image loading (third-party, single header)
├── stb_image_write.h    # PNG writing (third-party, single header)
└── Data/
    ├── Input/           # test.jpg, medium.png, large.png, xlarge.png
    └── Output/          # results are written here
```
