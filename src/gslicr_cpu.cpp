#include "gslicr_cpu.h"
#include "gslicr_common.h"

#include <chrono>
#include <cmath>
#include <limits>
#include <stdexcept>

namespace
{
    struct GSLICRAccumulator
    {
        double l = 0.0, a = 0.0, b = 0.0, x = 0.0, y = 0.0;
        int count = 0;
    };

    double elapsedMilliseconds(std::chrono::steady_clock::time_point start,
                               std::chrono::steady_clock::time_point stop)
    {
        return std::chrono::duration<double, std::milli>(stop - start).count();
    }
}

// Reference CPU pipeline: preprocessing, iterative SLIC, then shared connectivity.
GSLICRCPUResult runGSLICRCPU(GSLICRCPUResult runGSLICRCPU(const cv::Mat &image, int requested_superpixels,
                                 float compactness, int iterations,
                                 bool capture_pre_connectivity,
                                 bool validate_each_iteration)
{
    if (image.empty() || compactness <= 0.0f || iterations <= 0)
        throw std::runtime_error("gslicr: invalid image or SLIC parameters.");

    const auto start = std::chrono::steady_clock::now();
    const int width = image.cols, height = image.rows;
    const size_t pixel_count = size_t(width) * height;
    if (pixel_count > size_t(std::numeric_limits<int>::max()))
        throw std::runtime_error("gslicr: image exceeds 32-bit pixel indexing.");

    // Convert normalized BGR input to Lab once before the iterations.
    const auto lab_start = std::chrono::steady_clock::now();    const auto lab_start = std::chrono::steady_clock::now();
    cv::Mat image_float, lab;
    image.convertTo(image_float, CV_32FC3, 1.0 / 255.0);
    cv::cvtColor(image_float, lab, cv::COLOR_BGR2Lab);
    const auto lab_stop = std::chrono::steady_clock::now();

    // Build stable row-major center IDs and initialize their Lab/XY records.
    const auto grid_start = std::chrono::steady_clock::now();    const auto grid_start = std::chrono::steady_clock::now();
    const GSLICRGrid grid = makeGSLICRGrid(width, height, requested_superpixels);
    std::vector<float> centers = initializeGSLICRCenters(lab, grid);
    const auto grid_stop = std::chrono::steady_clock::now();
    std::vector<int> labels(pixel_count, -1);
    std::vector<GSLICRAccumulator> accumulators(grid.center_count);
    GSLICRCPUResult result;
    const float spatial_weight = (compactness / grid.nominal_step) *
                                 (compactness / grid.nominal_step);

    // Each iteration assigns every pixel, accumulates one record per center, then updates means.
    for (int iteration = 0; iteration < iterations; ++iteration)    for (int iteration = 0; iteration < iterations; ++iteration)
    {
        const auto assignment_start = std::chrono::steady_clock::now();
        std::fill(labels.begin(), labels.end(), -1);

        // Fixed-grid 3x3 candidate search. Center positions can move, but their
        // row-major grid IDs and each pixel's base cell remain stable.
        for (int y = 0; y < height; ++y)
        {
            const cv::Vec3f *row = lab.ptr<cv::Vec3f>(y);
            const int cell_y = gslicrGridCell(y, height, grid.rows);
            for (int x = 0; x < width; ++x)
            {
                const int cell_x = gslicrGridCell(x, width, grid.columns);
                const cv::Vec3f &pixel = row[x];
                const size_t pixel_index = size_t(y) * width + x;
                float best = std::numeric_limits<float>::max();
                int best_center = -1;

                // Ascending grid row then column defines tie order. Strict '<'
                // keeps the first center in that deterministic order.
                for (int gy = std::max(0, cell_y - 1); gy <= std::min(grid.rows - 1, cell_y + 1); ++gy)
                {
                    for (int gx = std::max(0, cell_x - 1); gx <= std::min(grid.columns - 1, cell_x + 1); ++gx)
                    {
                        const int center_id = gy * grid.columns + gx;
                        const size_t o = size_t(center_id) * 5;
                        const float dl = pixel[0] - centers[o];
                        const float da = pixel[1] - centers[o + 1];
                        const float db = pixel[2] - centers[o + 2];
                        const float dx = float(x) - centers[o + 3];
                        const float dy = float(y) - centers[o + 4];
                        const float distance = dl * dl + da * da + db * db +
                                               spatial_weight * (dx * dx + dy * dy);
                        if (distance < best)
                        {
                            best = distance;
                            best_center = center_id;
                        }
                    }
                }
                labels[pixel_index] = best_center;
            }
        }

        const auto assignment_stop = std::chrono::steady_clock::now();
        result.assignment_time_ms += elapsedMilliseconds(assignment_start, assignment_stop);
        // Reset accumulators and make one row-major pass over assigned pixels.
        const auto accumulation_start = std::chrono::steady_clock::now();        const auto accumulation_start = std::chrono::steady_clock::now();
        std::fill(accumulators.begin(), accumulators.end(), GSLICRAccumulator{});
        // A single row-major pass gives a simple CPU reference for the GPU
        // tiled reduction. Double sums reduce CPU accumulation error; centers
        // are stored back as floats, as they are on the GPU.
        for (int y = 0; y < height; ++y)
        {
            const cv::Vec3f *row = lab.ptr<cv::Vec3f>(y);
            for (int x = 0; x < width; ++x)
            {
                const int center_id = labels[size_t(y) * width + x];
                if (center_id < 0 || center_id >= grid.center_count)
                    throw std::runtime_error("gslicr CPU produced an invalid or unassigned pixel.");
                GSLICRAccumulator &acc = accumulators[center_id];
                const cv::Vec3f &pixel = row[x];
                acc.l += pixel[0];
                acc.a += pixel[1];
                acc.b += pixel[2];
                acc.x += x;
                acc.y += y;
                ++acc.count;
            }
        }

        const auto accumulation_stop = std::chrono::steady_clock::now();
        result.accumulation_time_ms += elapsedMilliseconds(accumulation_start, accumulation_stop);
        // Optional histogram comparison checks accumulated counts against labels.
        if (validate_each_iteration)        if (validate_each_iteration)
        {
            GSLICRIterationDiagnostic diagnostic;
            diagnostic.iteration = iteration + 1;
            diagnostic.pixel_count = int64_t(pixel_count);
            std::vector<int> histogram(grid.center_count, 0);
            for (int label : labels)
            {
                if (label == -1)
                {
                    ++diagnostic.unassigned_pixels;
                    continue;
                }
                if (label < 0 || label >= grid.center_count)
                {
                    ++diagnostic.invalid_ids;
                    continue;
                }
                ++histogram[label];
            }
            int count_mismatches = 0;
            for (int c = 0; c < grid.center_count; ++c)
            {
                const int cluster_count = accumulators[c].count;
                diagnostic.counter_sum += cluster_count;
                if (cluster_count == 0)
                    ++diagnostic.empty_clusters;
                if (cluster_count != histogram[c])
                    ++count_mismatches;
            }
            diagnostic.counter_difference = diagnostic.counter_sum - diagnostic.pixel_count;
            diagnostic.histogram_mismatches = count_mismatches;
            result.iteration_diagnostics.push_back(diagnostic);
        }

        const auto update_start = std::chrono::steady_clock::now();
        for (int c = 0; c < grid.center_count; ++c)
        {
            const GSLICRAccumulator &acc = accumulators[c];
            if (acc.count == 0)
                continue; // Preserve the previous center for an empty cluster.
            const double inv_count = 1.0 / acc.count;
            const size_t o = size_t(c) * 5;
            centers[o] = float(acc.l * inv_count);
            centers[o + 1] = float(acc.a * inv_count);
            centers[o + 2] = float(acc.b * inv_count);
            centers[o + 3] = float(acc.x * inv_count);
            centers[o + 4] = float(acc.y * inv_count);
        }
        const auto update_stop = std::chrono::steady_clock::now();
        result.center_update_time_ms += elapsedMilliseconds(update_start, update_stop);
    }

    result.width = width;
    result.height = height;
    result.initialized_centers = grid.center_count;
    result.lab_preprocessing_time_ms = elapsedMilliseconds(lab_start, lab_stop);
    result.grid_initialization_time_ms = elapsedMilliseconds(grid_start, grid_stop);
    result.centers = centers;
    result.labels = std::move(labels);
    std::vector<bool> used(grid.center_count, false);
    for (int label : result.labels)
    {
        if (label < 0 || label >= grid.center_count)
            ++result.unassigned_pixels;
        else
            used[label] = true;
    }
    for (bool present : used)
        if (present)
            ++result.superpixels_before_connectivity;
    result.empty_clusters = grid.center_count - result.superpixels_before_connectivity;
    if (capture_pre_connectivity)
        result.labels_before_connectivity = result.labels;

    // Connectivity is shared with the GPU result path and timed separately.
    const auto connectivity_start = std::chrono::steady_clock::now();    const auto connectivity_start = std::chrono::steady_clock::now();
    int reassigned = 0;
    result.num_superpixels = enforceGSLICRConnectivity(result.labels, width, height, &reassigned);
    const auto connectivity_stop = std::chrono::steady_clock::now();
    result.reassigned_pixels = reassigned;
    result.connectivity_time_ms = elapsedMilliseconds(connectivity_start, connectivity_stop);
    result.execution_time_ms = elapsedMilliseconds(start, connectivity_stop);
    result.image_processing_time_ms = elapsedMilliseconds(lab_start, connectivity_stop);
    return result;
}
