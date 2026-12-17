#include <iostream>
#include <string>
#include <vector>
#include <array>
#include <cmath>
#include <chrono>
#include <filesystem>
#include <omp.h>

#define STB_IMAGE_IMPLEMENTATION
#include "stb_image.h"

#define STB_IMAGE_WRITE_IMPLEMENTATION
#include "stb_image_write.h"

using namespace std;
namespace fs = std::filesystem;

constexpr int HISTOGRAM_SIZE = 256;


// ================= IMAGE LOADING =================

int* inputImage(int* w, int* h, const string& imagePath)
{
    int channels;

    unsigned char* data = stbi_load(
        imagePath.c_str(), w, h, &channels, 3
    );

    if (!data)
    {
        cerr << "Failed to load image: " << imagePath << endl;
        exit(1);
    }

    int totalPixels = (*w) * (*h);
    int* input = new int[totalPixels];

    for (int i = 0; i < totalPixels; i++)
    {
        int r = data[i * 3];
        int g = data[i * 3 + 1];
        int b = data[i * 3 + 2];

        input[i] = (r + g + b) / 3;
    }

    stbi_image_free(data);

    return input;
}


// ================= IMAGE SAVING =================

void createImage(
    const int* image,
    int width,
    int height,
    const string& outputPath
)
{
    int totalPixels = width * height;

    vector<unsigned char> output(totalPixels);

    #pragma omp parallel for
    for (int i = 0; i < totalPixels; i++)
    {
        int val = image[i];

        if (val < 0) val = 0;
        if (val > 255) val = 255;

        output[i] = static_cast<unsigned char>(val);
    }

    if (!stbi_write_png(
        outputPath.c_str(),
        width,
        height,
        1,
        output.data(),
        width
    ))
    {
        cerr << "Failed to save output image." << endl;
        exit(1);
    }

    cout << "Output saved: " << outputPath << endl;
}


// ================= PARALLEL HISTOGRAM =================

void calculateHistogramOpenMP(
    const int* image,
    int totalPixels,
    int histogram[HISTOGRAM_SIZE]
)
{
    int maxThreads = omp_get_max_threads();

    vector<array<int, HISTOGRAM_SIZE>> localHist(maxThreads);

    for (auto& hist : localHist)
        hist.fill(0);

    int actualThreads = 0;

    #pragma omp parallel shared(localHist, actualThreads)
    {
        int threadId = omp_get_thread_num();

        #pragma omp single
        actualThreads = omp_get_num_threads();

        #pragma omp for schedule(static)
        for (int i = 0; i < totalPixels; i++)
        {
            int intensity = image[i];

            localHist[threadId][intensity]++;
        }
    }

    // Merge local histograms.

    #pragma omp parallel for schedule(static)
    for (int intensity = 0; intensity < HISTOGRAM_SIZE; intensity++)
    {
        int total = 0;

        for (int t = 0; t < actualThreads; t++)
        {
            total += localHist[t][intensity];
        }

        histogram[intensity] = total;
    }
}


// ================= HISTOGRAM EQUALIZATION =================

void histogramEqualizationOpenMP(
    int* image,
    int totalPixels
)
{
    int histogram[HISTOGRAM_SIZE] = {0};

    double probability[HISTOGRAM_SIZE] = {0.0};
    double cdf[HISTOGRAM_SIZE] = {0.0};

    int lut[HISTOGRAM_SIZE] = {0};


    // Step 1: Calculate histogram.

    calculateHistogramOpenMP(
        image,
        totalPixels,
        histogram
    );


    // Step 2: Calculate probabilities.

    for (int i = 0; i < HISTOGRAM_SIZE; i++)
    {
        probability[i] =
            static_cast<double>(histogram[i]) / totalPixels;
    }


    // Step 3: Calculate cumulative distribution function.

    cdf[0] = probability[0];

    for (int i = 1; i < HISTOGRAM_SIZE; i++)
    {
        cdf[i] = cdf[i - 1] + probability[i];
    }


    // Step 4: Generate lookup table.

    for (int i = 0; i < HISTOGRAM_SIZE; i++)
    {
        lut[i] = static_cast<int>(
            floor(cdf[i] * 255.0)
        );
    }


    // Step 5: Apply LUT in parallel.

    #pragma omp parallel for schedule(static)
    for (int i = 0; i < totalPixels; i++)
    {
        image[i] = lut[image[i]];
    }
}


// ================= MAIN =================

int main(int argc, char* argv[])
{
    int ImageWidth = 0;
    int ImageHeight = 0;

    string img;

    if (argc >= 2)
    {
        img = argv[1];
    }
    else if (fs::exists("Data/Input/test.jpg"))
    {
        img = "Data/Input/test.jpg";
    }
    else
    {
        img = "../Data/Input/test.jpg";
    }

    string outputPath;

    if (argc >= 3)
    {
        outputPath = argv[2];
    }
    else if (fs::exists("Data"))
    {
        outputPath = "Data/Output/openmp_output.png";
    }
    else
    {
        outputPath = "../Data/Output/openmp_output.png";
    }


    int* imageData = inputImage(
        &ImageWidth,
        &ImageHeight,
        img
    );

    int totalPixels = ImageWidth * ImageHeight;

    omp_set_dynamic(0);

    cout << "OpenMP Histogram Equalization" << endl;
    cout << "Image: " << img << endl;
    cout << "Dimensions: "
         << ImageWidth << " x " << ImageHeight << endl;
    cout << "Total pixels: " << totalPixels << endl;
    cout << "Threads: " << omp_get_max_threads() << endl;


    // Measure computation time only.

    double start = omp_get_wtime();

    histogramEqualizationOpenMP(
        imageData,
        totalPixels
    );

    double stop = omp_get_wtime();

    double TotalTime = (stop - start) * 1000.0;


    // Save output image.

    fs::create_directories(
        fs::path(outputPath).parent_path()
    );

    createImage(
        imageData,
        ImageWidth,
        ImageHeight,
        outputPath
    );


    cout << "Execution time: "
         << TotalTime << " ms" << endl;

    delete[] imageData;

    return 0;
}
