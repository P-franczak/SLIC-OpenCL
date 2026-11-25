#pragma once

#include "gslicr_cpu.h"
#include <string>

// GPU output adds device setup, event timings, and accumulation selection.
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
    double parallel_accumulate_time_ms = 0.0;
    // Inclusive time from the parallel accumulation event; not additive.
    double partial_sums_prepare_write_time_ms = 0.0;
    double final_reduce_time_ms = 0.0;
    double update_time_ms = 0.0;
    double kernel_time_ms = 0.0;
    double upload_time_ms = 0.0;
    double download_time_ms = 0.0;
    double pipeline_time_ms = 0.0;
    int iterations = 0;
    int tile_width = 0;
    int tile_height = 0;
    std::string accumulation_variant = "reference";
    std::vector<float> centers;
    std::vector<GSLICRIterationDiagnostic> iteration_diagnostics;
};

GSLICRGPUResult runGSLICRGPU(const cv::Mat& image, int requested_superpixels,
                                    float compactness, int iterations,
                                    const std::string& device_selector = "gpu",
                                    bool capture_pre_connectivity = false,
                                    bool validate_each_iteration = false,
                                    const std::string& accumulation_variant = "reference");
