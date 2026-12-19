#include <mpi.h>
#include <omp.h>

#include <algorithm>
#include <array>
#include <chrono>
#include <cmath>
#include <filesystem>
#include <fstream>
#include <iomanip>
#include <iostream>
#include <limits>
#include <stdexcept>
#include <numeric>
#include <string>
#include <vector>

#define STB_IMAGE_IMPLEMENTATION
#include "stb_image.h"

#define STB_IMAGE_WRITE_IMPLEMENTATION
#include "stb_image_write.h"

namespace fs = std::filesystem;

constexpr int HISTOGRAM_SIZE = 256;
constexpr int MAX_PATH_LENGTH = 1024;

struct RunResult
{
    std::vector<int> pixels;
    double timeMs = 0.0;
};

std::vector<int> loadGrayscaleImage(const std::string& path, int& width, int& height)
{
    int channels = 0;
    unsigned char* data = stbi_load(path.c_str(), &width, &height, &channels, 3);

    if (data == nullptr)
    {
        throw std::runtime_error("Could not load image: " + path);
    }

    const int totalPixels = width * height;
    std::vector<int> image(totalPixels);

    for (int i = 0; i < totalPixels; ++i)
    {
        const int r = data[i * 3];
        const int g = data[i * 3 + 1];
        const int b = data[i * 3 + 2];
        image[i] = (r + g + b) / 3;
    }

    stbi_image_free(data);
    return image;
}

void saveGrayscaleImage(
    const std::vector<int>& image,
    int width,
    int height,
    const std::string& path)
{
    fs::path outputPath(path);
    if (!outputPath.parent_path().empty())
    {
        fs::create_directories(outputPath.parent_path());
    }

    std::vector<unsigned char> output(image.size());
    for (std::size_t i = 0; i < image.size(); ++i)
    {
        output[i] = static_cast<unsigned char>(
            std::clamp(image[i], 0, 255));
    }

    if (!stbi_write_png(
            path.c_str(), width, height, 1, output.data(), width))
    {
        throw std::runtime_error("Could not save image: " + path);
    }
}

std::array<int, HISTOGRAM_SIZE> buildLookupTable(
    const std::array<int, HISTOGRAM_SIZE>& histogram,
    int totalPixels)
{
    std::array<int, HISTOGRAM_SIZE> lut{};
    double cumulativeProbability = 0.0;

    for (int intensity = 0; intensity < HISTOGRAM_SIZE; ++intensity)
    {
        cumulativeProbability +=
            static_cast<double>(histogram[intensity]) / totalPixels;
        lut[intensity] = static_cast<int>(
            std::floor(cumulativeProbability * 255.0));
    }

    return lut;
}

RunResult runSequential(const std::vector<int>& input)
{
    RunResult result;
    result.pixels = input;

    const auto start = std::chrono::steady_clock::now();

    std::array<int, HISTOGRAM_SIZE> histogram{};
    for (int pixel : result.pixels)
    {
        ++histogram[pixel];
    }

    const auto lut = buildLookupTable(
        histogram, static_cast<int>(result.pixels.size()));

    for (int& pixel : result.pixels)
    {
        pixel = lut[pixel];
    }

    const auto stop = std::chrono::steady_clock::now();
    result.timeMs =
        std::chrono::duration<double, std::milli>(stop - start).count();

    return result;
}

RunResult runOpenMP(const std::vector<int>& input, int requestedThreads)
{
    RunResult result;
    result.pixels = input;

    omp_set_dynamic(0);
    omp_set_num_threads(requestedThreads);

    const double start = omp_get_wtime();

    const int maxThreads = omp_get_max_threads();
    std::vector<std::array<int, HISTOGRAM_SIZE>> localHistograms(maxThreads);
    for (auto& histogram : localHistograms)
    {
        histogram.fill(0);
    }

    int actualThreads = 0;

#pragma omp parallel shared(localHistograms, actualThreads)
    {
        const int threadId = omp_get_thread_num();

#pragma omp single
        actualThreads = omp_get_num_threads();

#pragma omp for schedule(static)
        for (int i = 0; i < static_cast<int>(result.pixels.size()); ++i)
        {
            ++localHistograms[threadId][result.pixels[i]];
        }
    }

    std::array<int, HISTOGRAM_SIZE> histogram{};

#pragma omp parallel for schedule(static)
    for (int intensity = 0; intensity < HISTOGRAM_SIZE; ++intensity)
    {
        int total = 0;
        for (int thread = 0; thread < actualThreads; ++thread)
        {
            total += localHistograms[thread][intensity];
        }
        histogram[intensity] = total;
    }

    const auto lut = buildLookupTable(
        histogram, static_cast<int>(result.pixels.size()));

#pragma omp parallel for schedule(static)
    for (int i = 0; i < static_cast<int>(result.pixels.size()); ++i)
    {
        result.pixels[i] = lut[result.pixels[i]];
    }

    result.timeMs = (omp_get_wtime() - start) * 1000.0;
    return result;
}

RunResult runMPI(
    const std::vector<int>& rootInput,
    int rootWidth,
    int rootHeight,
    int rank,
    int processCount)
{
    int totalPixels = (rank == 0) ? rootWidth * rootHeight : 0;
    MPI_Bcast(&totalPixels, 1, MPI_INT, 0, MPI_COMM_WORLD);

    std::vector<int> sendCounts(processCount);
    std::vector<int> displacements(processCount);

    if (rank == 0)
    {
        for (int process = 0; process < processCount; ++process)
        {
            sendCounts[process] = totalPixels / processCount;
            if (process < totalPixels % processCount)
            {
                ++sendCounts[process];
            }

            displacements[process] =
                (process == 0)
                    ? 0
                    : displacements[process - 1] + sendCounts[process - 1];
        }
    }

    const int localPixels =
        totalPixels / processCount +
        (rank < totalPixels % processCount ? 1 : 0);

    std::vector<int> localImage(localPixels);
    std::array<int, HISTOGRAM_SIZE> localHistogram{};
    std::array<int, HISTOGRAM_SIZE> globalHistogram{};
    std::array<int, HISTOGRAM_SIZE> lut{};

    MPI_Barrier(MPI_COMM_WORLD);
    const double start = MPI_Wtime();

    MPI_Scatterv(
        rank == 0 ? rootInput.data() : nullptr,
        rank == 0 ? sendCounts.data() : nullptr,
        rank == 0 ? displacements.data() : nullptr,
        MPI_INT,
        localImage.data(),
        localPixels,
        MPI_INT,
        0,
        MPI_COMM_WORLD);

    for (int pixel : localImage)
    {
        ++localHistogram[pixel];
    }

    MPI_Reduce(
        localHistogram.data(),
        globalHistogram.data(),
        HISTOGRAM_SIZE,
        MPI_INT,
        MPI_SUM,
        0,
        MPI_COMM_WORLD);

    if (rank == 0)
    {
        lut = buildLookupTable(globalHistogram, totalPixels);
    }

    MPI_Bcast(lut.data(), HISTOGRAM_SIZE, MPI_INT, 0, MPI_COMM_WORLD);

    for (int& pixel : localImage)
    {
        pixel = lut[pixel];
    }

    RunResult result;
    if (rank == 0)
    {
        result.pixels.resize(totalPixels);
    }

    MPI_Gatherv(
        localImage.data(),
        localPixels,
        MPI_INT,
        rank == 0 ? result.pixels.data() : nullptr,
        rank == 0 ? sendCounts.data() : nullptr,
        rank == 0 ? displacements.data() : nullptr,
        MPI_INT,
        0,
        MPI_COMM_WORLD);

    MPI_Barrier(MPI_COMM_WORLD);
    const double stop = MPI_Wtime();

    if (rank == 0)
    {
        result.timeMs = (stop - start) * 1000.0;
    }

    return result;
}

bool imagesAreIdentical(
    const std::vector<int>& first,
    const std::vector<int>& second)
{
    return first == second;
}

void writeComparisonCsv(
    const std::string& path,
    double sequentialMs,
    double openMPMs,
    int threadCount,
    double mpiMs,
    int processCount,
    bool openMPCorrect,
    bool mpiCorrect)
{
    fs::create_directories(fs::path(path).parent_path());
    std::ofstream file(path);

    if (!file)
    {
        throw std::runtime_error("Could not write comparison CSV: " + path);
    }

    file << "implementation,workers,time_ms,speedup,efficiency,correct\n";
    file << std::fixed << std::setprecision(6);
    file << "Sequential,1," << sequentialMs << ",1.000000,1.000000,true\n";
    file << "OpenMP," << threadCount << ","
         << openMPMs << ","
         << sequentialMs / openMPMs << ","
         << sequentialMs / openMPMs / threadCount << ","
         << (openMPCorrect ? "true" : "false") << "\n";
    file << "MPI," << processCount << ","
         << mpiMs << ","
         << sequentialMs / mpiMs << ","
         << sequentialMs / mpiMs / processCount << ","
         << (mpiCorrect ? "true" : "false") << "\n";
}

int main(int argc, char* argv[])
{
    MPI_Init(&argc, &argv);

    int rank = 0;
    int processCount = 1;
    MPI_Comm_rank(MPI_COMM_WORLD, &rank);
    MPI_Comm_size(MPI_COMM_WORLD, &processCount);

    int choice = 0;
    int threadCount = 4;
    char imagePath[MAX_PATH_LENGTH] = "Data/Input/test.jpg";

    if (rank == 0)
    {
        std::cout << "\n========================================\n"
                  << "     HISTOGRAM EQUALIZATION SYSTEM\n"
                  << "========================================\n"
                  << "1. Sequential\n"
                  << "2. OpenMP\n"
                  << "3. MPI\n"
                  << "4. Run all and compare\n"
                  << "0. Exit\n\n"
                  << "Your choice: ";
        std::cin >> choice;
        std::cin.ignore(
            std::numeric_limits<std::streamsize>::max(), '\n');

        if (choice >= 1 && choice <= 4)
        {
            std::cout << "Input image path [Data/Input/test.jpg]: ";
            std::string enteredPath;
            std::getline(std::cin, enteredPath);
            if (!enteredPath.empty())
            {
                std::copy_n(
                    enteredPath.c_str(),
                    std::min(enteredPath.size(), sizeof(imagePath) - 1),
                    imagePath);
                imagePath[std::min(
                    enteredPath.size(), sizeof(imagePath) - 1)] = '\0';
            }

            if (choice == 2 || choice == 4)
            {
                std::cout << "OpenMP thread count [4]: ";
                std::string enteredThreads;
                std::getline(std::cin, enteredThreads);
                if (!enteredThreads.empty())
                {
                    try
                    {
                        threadCount = std::stoi(enteredThreads);
                    }
                    catch (...)
                    {
                        threadCount = 4;
                    }
                }
                if (threadCount < 1)
                {
                    threadCount = 1;
                }
            }
        }
    }

    MPI_Bcast(&choice, 1, MPI_INT, 0, MPI_COMM_WORLD);
    MPI_Bcast(&threadCount, 1, MPI_INT, 0, MPI_COMM_WORLD);
    MPI_Bcast(imagePath, MAX_PATH_LENGTH, MPI_CHAR, 0, MPI_COMM_WORLD);

    if (choice == 0)
    {
        MPI_Finalize();
        return 0;
    }

    if (choice < 0 || choice > 4)
    {
        if (rank == 0)
        {
            std::cerr << "Invalid menu choice.\n";
        }
        MPI_Finalize();
        return 1;
    }

    int width = 0;
    int height = 0;
    std::vector<int> originalImage;

    try
    {
        if (rank == 0)
        {
            originalImage = loadGrayscaleImage(imagePath, width, height);
            std::cout << "\nImage: " << imagePath
                      << "\nDimensions: " << width << " x " << height
                      << "\nPixels: " << originalImage.size()
                      << "\nMPI processes available: " << processCount
                      << "\n\n";
        }

        if (choice == 1 || choice == 4)
        {
            if (rank == 0)
            {
                const RunResult sequential = runSequential(originalImage);
                saveGrayscaleImage(
                    sequential.pixels, width, height,
                    "Data/Output/sequential_output.png");

                std::cout << "Sequential completed: "
                          << sequential.timeMs << " ms\n";

                if (choice == 4)
                {
                    // Keep the sequential result and timing for the comparison below.
                    // The OpenMP and MPI runs use the same untouched input image.
                    const RunResult openMP =
                        runOpenMP(originalImage, threadCount);
                    saveGrayscaleImage(
                        openMP.pixels, width, height,
                        "Data/Output/openmp_output.png");

                    std::cout << "OpenMP (" << threadCount << " threads) completed: "
                              << openMP.timeMs << " ms\n";

                    // All ranks must enter runMPI; rank 0 retains the reference results.
                    // Store the first two results until the MPI run completes.
                    const RunResult mpi = runMPI(
                        originalImage, width, height, rank, processCount);

                    saveGrayscaleImage(
                        mpi.pixels, width, height,
                        "Data/Output/mpi_output.png");

                    const bool openMPCorrect =
                        imagesAreIdentical(sequential.pixels, openMP.pixels);
                    const bool mpiCorrect =
                        imagesAreIdentical(sequential.pixels, mpi.pixels);

                    writeComparisonCsv(
                        "Data/Output/comparison.csv",
                        sequential.timeMs,
                        openMP.timeMs,
                        threadCount,
                        mpi.timeMs,
                        processCount,
                        openMPCorrect,
                        mpiCorrect);

                    std::cout << "\n============== COMPARISON ==============\n"
                              << std::left << std::setw(16) << "Method"
                              << std::right << std::setw(12) << "Time (ms)"
                              << std::setw(12) << "Speedup"
                              << std::setw(12) << "Correct" << "\n"
                              << std::string(52, '-') << "\n";

                    std::cout << std::left << std::setw(16) << "Sequential"
                              << std::right << std::setw(12) << sequential.timeMs
                              << std::setw(12) << "1.00x"
                              << std::setw(12) << "YES" << "\n";

                    std::cout << std::left << std::setw(16) << "OpenMP"
                              << std::right << std::setw(12) << openMP.timeMs
                              << std::setw(11)
                              << sequential.timeMs / openMP.timeMs << "x"
                              << std::setw(12) << (openMPCorrect ? "YES" : "NO") << "\n";

                    std::cout << std::left << std::setw(16) << "MPI"
                              << std::right << std::setw(12) << mpi.timeMs
                              << std::setw(11)
                              << sequential.timeMs / mpi.timeMs << "x"
                              << std::setw(12) << (mpiCorrect ? "YES" : "NO") << "\n";

                    std::cout << "\nCSV saved: Data/Output/comparison.csv\n"
                              << "Output images saved in Data/Output/.\n";
                }
            }
            else if (choice == 4)
            {
                // Non-root ranks must join the MPI portion of "run all".
                runMPI(originalImage, width, height, rank, processCount);
            }
        }
        else if (choice == 2)
        {
            if (rank == 0)
            {
                const RunResult openMP = runOpenMP(originalImage, threadCount);
                saveGrayscaleImage(
                    openMP.pixels, width, height,
                    "Data/Output/openmp_output.png");
                std::cout << "OpenMP completed: " << openMP.timeMs << " ms\n";
            }
        }
        else if (choice == 3)
        {
            const RunResult mpi = runMPI(
                originalImage, width, height, rank, processCount);

            if (rank == 0)
            {
                saveGrayscaleImage(
                    mpi.pixels, width, height,
                    "Data/Output/mpi_output.png");
                std::cout << "MPI completed using " << processCount
                          << " processes: " << mpi.timeMs << " ms\n";
            }
        }
    }
    catch (const std::exception& error)
    {
        if (rank == 0)
        {
            std::cerr << "Error: " << error.what() << "\n";
        }
        MPI_Abort(MPI_COMM_WORLD, 1);
    }

    MPI_Finalize();
    return 0;
}
