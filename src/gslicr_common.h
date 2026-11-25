#pragma once

#include <opencv2/opencv.hpp>
#include <cstddef>
#include <cstdint>
#include <vector>

// Shared output and timing fields for the gslicr CPU and GPU paths.
struct GSLICRResult
{
    std::vector<int> labels;
    int width = 0, height = 0, num_superpixels = 0;
    double execution_time_ms = 0.0, connectivity_time_ms = 0.0;
    int reassigned_pixels = 0;
};

// Fixed row-major center grid shared by CPU assignment and GPU kernels.
struct GSLICRGrid
{
    int columns = 0, rows = 0, center_count = 0;
    float spacing_x = 0.0f, spacing_y = 0.0f, nominal_step = 0.0f;
};

GSLICRGrid makeGSLICRGrid(int width, int height, int requested_centers);
int gslicrGridCell(int coordinate, int pixel_extent, int cell_count);
std::vector<float> initializeGSLICRCenters(const cv::Mat& lab, const GSLICRGrid& grid);
size_t gslicrTileSlotCapacity(int width, int height, int tile_width, int tile_height,
                              const GSLICRGrid& grid);

// Shared connectivity repair is deliberately identical for CPU and GPU labels.
int enforceGSLICRConnectivity(std::vector<int>& labels, int width, int height,
                              int* reassigned_pixels = nullptr);
cv::Mat drawGSLICRBoundaries(const cv::Mat& image, const GSLICRResult& result);
cv::Mat drawGSLICRBoundariesOnePixel(const cv::Mat& image, const GSLICRResult& result);
