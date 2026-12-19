#include <iostream>
#include <string>
#include <ctime>
#include <filesystem>

#define STB_IMAGE_IMPLEMENTATION
#include "stb_image.h"

#define STB_IMAGE_WRITE_IMPLEMENTATION
#include "stb_image_write.h"
#include <mpi.h>
#include <cmath>

using namespace std;
using namespace filesystem;

int *inputImage(int *w, int *h, const string &imagePath)
{
    int channels;
    // Force 3 channels (RGB) regardless of whether source is PNG/JPG/RGBA
    unsigned char *data = stbi_load(imagePath.c_str(), w, h, &channels, 3);
    if (!data)
    {
        cerr << "Failed to load image: " << imagePath << endl;
        exit(1);
    }

    int totalPixels = (*w) * (*h);
    int *input = new int[totalPixels];

    for (int i = 0; i < totalPixels; i++)
    {
        int r = data[i * 3 + 0];
        int g = data[i * 3 + 1];
        int b = data[i * 3 + 2];
        input[i] = (r + g + b) / 3;
    }

    stbi_image_free(data);
    return input;
}

void createImage(const int *image, int width, int height, int index)
{
    create_directories("../Data/Output");

    int totalPixels = width * height;
    unsigned char *output = new unsigned char[totalPixels];

    for (int i = 0; i < totalPixels; i++)
    {
        int val = image[i];
        if (val < 0)
            val = 0;
        if (val > 255)
            val = 255;
        output[i] = static_cast<unsigned char>(val);
    }

    string outPath = "./Data/Output/MPI_RES" + to_string(index) + ".png";
    stbi_write_png(outPath.c_str(), width, height, 1, output, width);

    delete[] output;
    cout << "result Image Saved " << index << endl;
}

int main(int argc, char *argv[])
{
    int ImageWidth = 0, ImageHeight = 0;
    double TotalTime = 0;
    int rank, size, totalPixels = 0;
    int *imageData = nullptr;

    int globalHistogram[256] = {0};
    double probability[256] = {0};
    int intensity[256] = {0};

    MPI_Init(&argc, &argv);
    MPI_Comm_rank(MPI_COMM_WORLD, &rank);
    MPI_Comm_size(MPI_COMM_WORLD, &size);
    int *sendCounts = new int[size];
    int *displacements = new int[size];

    if (rank == 0)
    {
        string img = (argc >= 2) ? argv[1] : "./Data/Input/test.jpg";
        imageData = inputImage(&ImageWidth, &ImageHeight, img);
        totalPixels = ImageWidth * ImageHeight;
        for (int i = 0; i < size; i++)
        {
            sendCounts[i] = totalPixels / size;

            if (i < totalPixels % size)
                sendCounts[i]++;

            if (i == 0)
                displacements[i] = 0;
            else
                displacements[i] = displacements[i - 1] + sendCounts[i - 1];
        }
    }

    MPI_Barrier(MPI_COMM_WORLD);
    double start = MPI_Wtime();

    MPI_Bcast(&totalPixels, 1, MPI_INT, 0, MPI_COMM_WORLD);

    int localPixels = totalPixels / size;

    if (rank < totalPixels % size)
        localPixels++;

    int *localImage = new int[localPixels];

    MPI_Scatterv(
        imageData,
        sendCounts,
        displacements,
        MPI_INT,
        localImage,
        localPixels,
        MPI_INT,
        0,
        MPI_COMM_WORLD);

    int localHistogram[256] = {0};

    for (int i = 0; i < localPixels; i++)
    {
        int freq = localImage[i];
        localHistogram[freq]++;
    }

    MPI_Reduce(
        localHistogram,
        globalHistogram,
        256,
        MPI_INT,
        MPI_SUM,
        0,
        MPI_COMM_WORLD);

    if (rank == 0)
    {
        for (int i = 0; i < 256; i++)
        {
            probability[i] = (double)globalHistogram[i] / totalPixels; // probability
            if (i != 0)
                probability[i] = probability[i] + probability[i - 1]; // cumulative probability
            intensity[i] = floor(probability[i] * 255);
        }
    }

    MPI_Bcast(
        intensity,
        256,
        MPI_INT,
        0,
        MPI_COMM_WORLD);
    for (int i = 0; i < localPixels; i++)
    {
        localImage[i] = intensity[localImage[i]];
    }

    MPI_Gatherv(
        localImage,
        localPixels,
        MPI_INT,
        imageData,
        sendCounts,
        displacements,
        MPI_INT,
        0,
        MPI_COMM_WORLD);
    /*
        Image processing logic goes here
    */

    MPI_Barrier(MPI_COMM_WORLD);
    double stop = MPI_Wtime();

    if (rank == 0)
    {
        createImage(imageData, ImageWidth, ImageHeight, 1);
        TotalTime = (stop - start) * 1000.0;
        cout << "time: " << TotalTime << " ms" << endl;
    }
    delete[] imageData;
    delete[] sendCounts;
    delete[] displacements;
    delete[] localImage;

    MPI_Finalize();

    return 0;
}