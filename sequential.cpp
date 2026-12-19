#include <iostream>
#include <string>
#include <chrono>
#include <cmath>
#include <filesystem>

#define STB_IMAGE_IMPLEMENTATION
#include "stb_image.h"

#define STB_IMAGE_WRITE_IMPLEMENTATION
#include "stb_image_write.h"

using namespace std;
using namespace filesystem;

int *inputImage(int *w, int *h, const string &imagePath)
{
    int channels;
    // Force 3 channels (RGB) regardless o§f whether source is PNG/JPG/RGBA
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
    create_directories("./Data/Output");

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

    string outPath = "./Data/Output/outputRes" + to_string(index) + ".png";
    stbi_write_png(outPath.c_str(), width, height, 1, output, width);

    delete[] output;
    cout << "result Image Saved " << index << endl;
}

int main(int argc, char *argv[])
{
    int ImageWidth = 0, ImageHeight = 0;
    double TotalTime = 0;

    string img = (argc >= 2) ? argv[1] : "./Data/Input/test.jpg";
    int *imageData = inputImage(&ImageWidth, &ImageHeight, img);

    int totalPixels = ImageWidth * ImageHeight;
    int histogram[256] = {0};
    double probability[256] = {0.0};
    double cdf[256] = {0.0};
    int lut[256] = {0};

    auto start_s = chrono::high_resolution_clock::now();

    // Step 1: Count pixel frequencies for each intensity level
    for (int i = 0; i < totalPixels; i++)
    {
        histogram[imageData[i]]++;
    }

    // Step 2: Calculate probability (count / total_pixels)
    for (int i = 0; i < 256; i++)
    {
        probability[i] = static_cast<double>(histogram[i]) / totalPixels;
    }

    // Step 3: Compute Cumulative Distribution Function (CDF)
    cdf[0] = probability[0];
    for (int i = 1; i < 256; i++)
    {
        cdf[i] = cdf[i - 1] + probability[i];
    }

    // Step 4: Scale CDF by 255 and apply floor() rounding to build LUT
    for (int i = 0; i < 256; i++)
    {
        lut[i] = static_cast<int>(floor(cdf[i] * 255.0));
    }

    // Step 5: Remap every input pixel using the LUT
    for (int i = 0; i < totalPixels; i++)
    {
        imageData[i] = lut[imageData[i]];
    }

    auto stop_s = chrono::high_resolution_clock::now();
    TotalTime = chrono::duration<double, milli>(stop_s - start_s).count();
    createImage(imageData, ImageWidth, ImageHeight, 1);
    cout << "time: " << TotalTime << " ms" << endl;

    delete[] imageData;
    return 0;
}