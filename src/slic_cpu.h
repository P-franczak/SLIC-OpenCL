
#pragma once

#include <opencv2/opencv.hpp>
#include <vector>

// Shared CPU/GPU output. Labels are row-major center IDs after connectivity
// repair; num_superpixels counts distinct final labels.
struct SLICResult
{
    std::vector<int> labels;
    std::vector<cv::Mat> iteration_labels;

    int width = 0;
    int height = 0;
    int num_superpixels = 0;

    double execution_time_ms = 0.0;
    double connectivity_time_ms = 0.0;
    int reassigned_pixels = 0;
};

// Repairs disconnected same-label regions using the existing component graph
// and BFS procedure; optionally returns the number of changed pixels.
int enforceSLICConnectivity(std::vector<int>& labels, int width, int height,
                            int* reassigned_pixels = nullptr);

// CPU reference: OpenCV Lab conversion, regular centers, iterative SLIC, then
// CPU connectivity enforcement. Kept for correctness/performance comparison.
SLICResult runSLICCPU(
    const cv::Mat &image,
    int requested_superpixels,
    float compactness,
    int iterations,
    bool capture_iterations = false);

// Shared visualization routine for CPU and GPU label maps.
cv::Mat drawSLICBoundaries(
    const cv::Mat &image,
    const SLICResult &result);
