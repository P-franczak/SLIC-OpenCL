#pragma once

#include "gslicr_common.h"
#include <cstdint>
#include <vector>

// Per-iteration count and label-histogram checks collected by --validate.
struct GSLICRIterationDiagnostic
{
    int iteration = 0;
    int64_t counter_sum = 0;
    int64_t pixel_count = 0;
    int64_t counter_difference = 0;
    int empty_clusters = 0;
    int invalid_ids = 0;
    int unassigned_pixels = 0;
    int histogram_mismatches = 0;
};

// CPU output extends shared labels/timings with centers and stage diagnostics.
struct GSLICRCPUResult : GSLICRResult
{
    int initialized_centers = 0;
    int superpixels_before_connectivity = 0;
    int empty_clusters = 0;
    int unassigned_pixels = 0;
    double lab_preprocessing_time_ms = 0.0;
    double grid_initialization_time_ms = 0.0;
    double image_processing_time_ms = 0.0;
    double assignment_time_ms = 0.0;
    double accumulation_time_ms = 0.0;
    double center_update_time_ms = 0.0;
    std::vector<int> labels_before_connectivity;
    std::vector<float> centers;
    std::vector<GSLICRIterationDiagnostic> iteration_diagnostics;
};

GSLICRCPUResult runGSLICRCPU(const cv::Mat& image, int requested_superpixels,
                                 float compactness, int iterations,
                                 bool capture_pre_connectivity = false,
                                 bool validate_each_iteration = false);
