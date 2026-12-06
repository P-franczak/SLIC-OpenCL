#pragma once

#include "slic_gslicr_cpu.h"
#include <string>

struct GSLICRGPUResult : GSLICRCPUResult
{
    double initialization_time_ms = 0.0;
    double device_discovery_time_ms = 0.0;
    double context_queue_time_ms = 0.0;
    double kernel_compilation_time_ms = 0.0;
    double kernel_object_creation_time_ms = 0.0;
    double buffer_allocation_time_ms = 0.0;
    double kernel_configuration_time_ms = 0.0;
    double device_setup_time_ms = 0.0;
    double clear_time_ms = 0.0;
    double assign_time_ms = 0.0;
    double tiled_accumulate_time_ms = 0.0;
    double final_reduce_time_ms = 0.0;
    double update_time_ms = 0.0;
    double kernel_time_ms = 0.0;
    double upload_time_ms = 0.0;
    double download_time_ms = 0.0;
    double pipeline_time_ms = 0.0;
    int iterations = 0;
    int tile_width = 0;
    int tile_height = 0;
    std::vector<float> centers;
    std::vector<GSLICRIterationDiagnostic> iteration_diagnostics;
};

GSLICRGPUResult runSLICGSLICROpenCL(const cv::Mat& image, int requested_superpixels,
                                    float compactness, int iterations,
                                    const std::string& device_selector = "gpu",
                                    bool capture_pre_connectivity = false,
                                    bool validate_each_iteration = false,
                                    bool capture_iterations = false);
