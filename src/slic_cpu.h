
#pragma once

#include <opencv2/opencv.hpp>
#include <vector>

struct SLICResult
{
    std::vector<int> labels;

    int width = 0;
    int height = 0;
    int num_superpixels = 0;

    double execution_time_ms = 0.0;
    double connectivity_time_ms = 0.0;
    int reassigned_pixels = 0;
};

int enforceSLICConnectivity(std::vector<int>& labels, int width, int height,
                            int* reassigned_pixels = nullptr);

SLICResult runSLICCPU(
    const cv::Mat &image,
    int requested_superpixels,
    float compactness,
    int iterations);

cv::Mat drawSLICBoundaries(
    const cv::Mat &image,
    const SLICResult &result);
