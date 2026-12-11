#include <iostream>
#include <string>
#include <ctime>
#include <filesystem>

#define STB_IMAGE_IMPLEMENTATION
#include "stb_image.h"

#define STB_IMAGE_WRITE_IMPLEMENTATION
#include "stb_image_write.h"

using namespace std;
using namespace filesystem;

int* inputImage(int* w, int* h, const string& imagePath)
{
    int channels;
    // Force 3 channels (RGB) regardless o§f whether source is PNG/JPG/RGBA
    unsigned char* data = stbi_load(imagePath.c_str(), w, h, &channels, 3);
    if (!data)
    {
        cerr << "Failed to load image: " << imagePath << endl;
        exit(1);
    }

    int totalPixels = (*w) * (*h);
    int* input = new int[totalPixels];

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

void createImage(const int* image, int width, int height, int index)
{
    create_directories("../Data/Output");

    int totalPixels = width * height;
    unsigned char* output = new unsigned char[totalPixels];

    for (int i = 0; i < totalPixels; i++)
    {
        int val = image[i];
        if (val < 0) val = 0;
        if (val > 255) val = 255;
        output[i] = static_cast<unsigned char>(val);
    }

    string outPath = "../Data/Output/outputRes" + to_string(index) + ".png";
    stbi_write_png(outPath.c_str(), width, height, 1, output, width);

    delete[] output;
    cout << "result Image Saved " << index << endl;
}

int main()
{
    int ImageWidth = 0, ImageHeight = 0;
    double TotalTime = 0;

    string img = "../Data/Input/image.png";
    int* imageData = inputImage(&ImageWidth, &ImageHeight, img);

    clock_t start_s = clock();
    /*
        Image processing logic goes here
    */
    clock_t stop_s = clock();

    TotalTime += (stop_s - start_s) / double(CLOCKS_PER_SEC) * 1000.0;
    createImage(imageData, ImageWidth, ImageHeight, 1);
    cout << "time: " << TotalTime << " ms" << endl;

    delete[] imageData;
    return 0;
}
