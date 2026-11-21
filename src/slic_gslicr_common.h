#pragma once

#include <opencv2/opencv.hpp>
#include <algorithm>
#include <cmath>
#include <cstdint>
#include <limits>
#include <stdexcept>
#include <vector>

// Shared geometry for the gslicr-inspired variant. Center IDs are row-major
// grid coordinates and never change when the center's [x,y] mean moves.
struct GSLICRGrid
{
    int columns = 0;
    int rows = 0;
    int center_count = 0;
    float spacing_x = 0.0f;
    float spacing_y = 0.0f;
    float nominal_step = 0.0f;
};

inline GSLICRGrid makeGSLICRGrid(int width, int height, int requested_centers)
{
    if (width <= 0 || height <= 0 || requested_centers <= 0)
        throw std::runtime_error("gslicr: invalid image dimensions or center count.");
    const float initial_step = std::sqrt(float(size_t(width) * size_t(height)) / requested_centers);
    GSLICRGrid g;
    g.columns = std::max(1, int(std::round(width / initial_step)));
    g.rows = std::max(1, int(std::round(height / initial_step)));
    g.spacing_x = float(width) / g.columns;
    g.spacing_y = float(height) / g.rows;
    g.nominal_step = std::sqrt(g.spacing_x * g.spacing_y);
    const int64_t count = int64_t(g.columns) * g.rows;
    if (count > std::numeric_limits<int>::max() / 5)
        throw std::runtime_error("gslicr: center grid exceeds safe 32-bit kernel indexing.");
    g.center_count = g.columns * g.rows;
    return g;
}

// Integer-rational grid lookup: floor(pixel * cell_count / pixel_extent).
// This is the exact partition represented by spacing=extent/cell_count and
// avoids host/device floating-point division differences at cell boundaries.
inline int gslicrGridCell(int coordinate, int pixel_extent, int cell_count)
{
    const int64_t scaled = int64_t(coordinate) * cell_count;
    return std::clamp(int(scaled / pixel_extent), 0, cell_count - 1);
}

// Center records use five packed floats [L,a,b,x,y], matching the OpenCL ABI.
inline std::vector<float> initializeGSLICRCenters(const cv::Mat& lab, const GSLICRGrid& g)
{
    std::vector<float> centers(size_t(g.center_count) * 5);
    for (int gy = 0; gy < g.rows; ++gy)
    {
        for (int gx = 0; gx < g.columns; ++gx)
        {
            const int x = std::clamp(int((gx + 0.5f) * g.spacing_x), 0, lab.cols - 1);
            const int y = std::clamp(int((gy + 0.5f) * g.spacing_y), 0, lab.rows - 1);
            const cv::Vec3f color = lab.at<cv::Vec3f>(y, x);
            const size_t offset = size_t(gy * g.columns + gx) * 5;
            centers[offset + 0] = color[0];
            centers[offset + 1] = color[1];
            centers[offset + 2] = color[2];
            centers[offset + 3] = float(x);
            centers[offset + 4] = float(y);
        }
    }
    return centers;
}

struct GSLICRTileCells
{
    int min_x, max_x, min_y, max_y;
    int columns() const { return max_x - min_x + 1; }
    int rows() const { return max_y - min_y + 1; }
    size_t slots() const { return size_t(columns()) * rows(); }
};

// Return the union of static 3x3 candidate centers needed by pixels in a tile.
// Expand the tile's base-cell bounds by one cell in each direction.
inline GSLICRTileCells gslicrTileCells(int tile_x, int tile_y, int tile_width,
                                      int tile_height, int image_width,
                                      int image_height, const GSLICRGrid& g)
{
    const int x1 = std::min(image_width - 1, tile_x + tile_width - 1);
    const int y1 = std::min(image_height - 1, tile_y + tile_height - 1);
    const int cell_x0 = gslicrGridCell(tile_x, image_width, g.columns);
    const int cell_x1 = gslicrGridCell(x1, image_width, g.columns);
    const int cell_y0 = gslicrGridCell(tile_y, image_height, g.rows);
    const int cell_y1 = gslicrGridCell(y1, image_height, g.rows);
    return {std::max(0, cell_x0 - 1), std::min(g.columns - 1, cell_x1 + 1),
            std::max(0, cell_y0 - 1), std::min(g.rows - 1, cell_y1 + 1)};
}

inline size_t gslicrTileSlotCapacity(int width, int height, int tile_width,
                                    int tile_height, const GSLICRGrid& g)
{
    // A tile of L pixels can intersect at most ceil(L*grid/image)+1 base
    // cells. The 3x3 neighborhood expands this by one cell on each side.
    // This is a conservative upper bound, independent of host float rounding.
    const int64_t x_span = (int64_t(tile_width) * g.columns + width - 1) / width + 3;
    const int64_t y_span = (int64_t(tile_height) * g.rows + height - 1) / height + 3;
    return size_t(std::min<int64_t>(g.columns, x_span)) *
           size_t(std::min<int64_t>(g.rows, y_span));
}
