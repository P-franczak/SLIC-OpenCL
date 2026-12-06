#pragma once
#include "slic_cpu.h"
#include <string>

// Common labels/connectivity result plus event-summed kernel and pipeline
// timings. Per-kernel values are totals over all iterations.
struct SLICGPUResult : SLICResult
{
    double kernel_time_ms = 0.0;
    double clear_time_ms = 0.0;
    double assign_time_ms = 0.0;
    double accumulate_time_ms = 0.0;
    double update_time_ms = 0.0;
    double upload_time_ms = 0.0;
    double download_time_ms = 0.0;
    double pipeline_time_ms = 0.0;
    int iterations = 0;
};

SLICGPUResult runSLICOpenCL(const cv::Mat &image, int requested_superpixels,
                            float compactness, int iterations,
                            const std::string &device_selector = "gpu",
                            bool capture_iterations = false);
