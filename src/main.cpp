#include "gslicr_common.h"
#include "gslicr_cpu.h"
#include "gslicr_opencl.h"
#include "gpu_manager.h"

#include <opencv2/opencv.hpp>
#include <algorithm>
#include <cmath>
#include <cstdint>
#include <filesystem>
#include <iostream>
#include <limits>
#include <stdexcept>
#include <string>
#include <vector>

namespace
{
// CPU/GPU comparison and reporting helpers.
struct AgreementMetricsnamespace
{
struct AgreementMetrics
{
    size_t direct_different = 0;
    size_t bijective_different = 0;
    size_t many_to_one_different = 0;
    double direct_percent = 0.0;
    double bijective_percent = 0.0;
    double many_to_one_percent = 0.0;
};

// Build an overlap matrix, then score direct, bijective, and legacy many-to-one matches.
AgreementMetrics compareLabelMaps(AgreementMetrics compareLabelMaps(const std::vector<int>& cpu, const std::vector<int>& gpu)
{
    if (cpu.size() != gpu.size() || cpu.empty())
        throw std::runtime_error("Cannot compare label maps with different or empty sizes.");
    int label_count = 1;
    for (size_t i = 0; i < cpu.size(); ++i)
    {
        if (cpu[i] < 0 || gpu[i] < 0)
            throw std::runtime_error("Cannot compare maps containing invalid labels.");
        label_count = std::max(label_count, std::max(cpu[i], gpu[i]) + 1);
    }
    std::vector<std::vector<int64_t>> overlap(label_count, std::vector<int64_t>(label_count, 0));
    AgreementMetrics result;
    for (size_t i = 0; i < cpu.size(); ++i)
    {
        ++overlap[gpu[i]][cpu[i]];
        if (cpu[i] != gpu[i]) ++result.direct_different;
    }

    // Historical independent best-overlap score, explicitly many-to-one.
    int64_t many_to_one_matches = 0;
    for (int g = 0; g < label_count; ++g)
    {
        int64_t best = 0;
        for (int c = 0; c < label_count; ++c) best = std::max(best, overlap[g][c]);
        many_to_one_matches += best;
    }
    result.many_to_one_different = cpu.size() - size_t(many_to_one_matches);

    // Hungarian assignment maximizes overlap with a one-to-one label mapping.
    const int n = label_count;
    const int64_t inf = std::numeric_limits<int64_t>::max() / 4;
    std::vector<int64_t> u(n + 1, 0), v(n + 1, 0), min_value(n + 1);
    std::vector<int> matching(n + 1, 0), way(n + 1, 0);
    for (int i = 1; i <= n; ++i)
    {
        matching[0] = i;
        int j0 = 0;
        std::fill(min_value.begin(), min_value.end(), inf);
        std::vector<bool> used(n + 1, false);
        do
        {
            used[j0] = true;
            const int i0 = matching[j0];
            int j1 = 0;
            int64_t delta = inf;
            for (int j = 1; j <= n; ++j)
            {
                if (used[j]) continue;
                const int64_t current = -overlap[i0 - 1][j - 1] - u[i0] - v[j];
                if (current < min_value[j]) { min_value[j] = current; way[j] = j0; }
                if (min_value[j] < delta) { delta = min_value[j]; j1 = j; }
            }
            for (int j = 0; j <= n; ++j)
            {
                if (used[j]) { u[matching[j]] += delta; v[j] -= delta; }
                else min_value[j] -= delta;
            }
            j0 = j1;
        } while (matching[j0] != 0);
        do
        {
            const int j1 = way[j0];
            matching[j0] = matching[j1];
            j0 = j1;
        } while (j0 != 0);
    }
    int64_t bijective_matches = 0;
    for (int j = 1; j <= n; ++j)
        if (matching[j] != 0) bijective_matches += overlap[matching[j] - 1][j - 1];
    result.bijective_different = cpu.size() - size_t(bijective_matches);
    result.direct_percent = 100.0 * double(cpu.size() - result.direct_different) / cpu.size();
    result.bijective_percent = 100.0 * double(cpu.size() - result.bijective_different) / cpu.size();
    result.many_to_one_percent = 100.0 * double(cpu.size() - result.many_to_one_different) / cpu.size();
    return result;
}

void printAgreement(const char* stage, const AgreementMetrics& metrics)
{
    std::cout << "  " << stage << ": direct " << metrics.direct_percent
              << "% (" << metrics.direct_different << " different pixels), bijective "
              << metrics.bijective_percent << "% (" << metrics.bijective_different
              << " different), many-to-one " << metrics.many_to_one_percent << "%\n";
}

void printIterationDiagnostics(const char* side,
                               const std::vector<GSLICRIterationDiagnostic>& diagnostics)
{
    for (const auto& d : diagnostics)
        std::cout << "  " << side << " iteration " << d.iteration
                  << ": counters=" << d.counter_sum << ", pixels=" << d.pixel_count
                  << ", difference=" << d.counter_difference
                  << ", empty clusters=" << d.empty_clusters
                  << ", invalid IDs=" << d.invalid_ids
                  << ", unassigned=" << d.unassigned_pixels
                  << ", histogram mismatches=" << d.histogram_mismatches << "\n";
}

// Present OpenCL event totals separately from host-side pipeline stages.
void printGPUProfile(void printGPUProfile(const GSLICRGPUResult& gpu)
{
    const double accumulation_time = gpu.accumulation_variant == "parallel"
        ? gpu.parallel_accumulate_time_ms : gpu.tiled_accumulate_time_ms;
    const auto kernel = [&](const char* name, double ms)
    {
        std::cout << name << ": total " << ms << " ms, average "
                  << ms / gpu.iterations << " ms/iteration\n";
    };
    std::cout << "========== GSLICR OPENCL PROFILING ==========\n"
              << "Accumulation: " << gpu.accumulation_variant << " | tile "
              << gpu.tile_width << " x " << gpu.tile_height << "\n";
    kernel("clear_accumulators", gpu.clear_time_ms);
    kernel("assign_pixels", gpu.assign_time_ms);
    if (gpu.accumulation_variant == "parallel")
    {
        kernel("tiled_accumulate_parallel", gpu.parallel_accumulate_time_ms);
        std::cout << "Partial-sum preparation/write (included in parallel kernel): "
                  << gpu.partial_sums_prepare_write_time_ms << " ms\n";
    }
    else kernel("tiled_accumulate reference", gpu.tiled_accumulate_time_ms);
    kernel("final_reduce", gpu.final_reduce_time_ms);
    kernel("update_centers", gpu.update_time_ms);
    std::cout << "Total kernel event sum: " << gpu.kernel_time_ms << " ms\n"
              << "\n========== GSLICR STAGE TIMINGS ==========\n"
              << "Lab preprocessing: " << gpu.lab_preprocessing_time_ms
              << " ms | grid/center initialization: " << gpu.grid_initialization_time_ms << " ms\n"
              << "OpenCL discovery: " << gpu.device_discovery_time_ms << " ms | context/queue: "
              << gpu.context_queue_time_ms << " ms | compilation: " << gpu.kernel_compilation_time_ms
              << " ms | kernel objects: " << gpu.kernel_object_creation_time_ms
              << " ms | buffer allocation: " << gpu.buffer_allocation_time_ms
              << " ms | kernel configuration: " << gpu.kernel_configuration_time_ms << " ms\n"
              << "Setup wall (legacy initialization): " << gpu.initialization_time_ms
              << " ms | discovery-through-configuration: " << gpu.device_setup_time_ms << " ms\n"
              << "Image pipeline: H2D " << gpu.upload_time_ms << " ms | assignment "
              << gpu.assign_time_ms << " ms | " << gpu.accumulation_variant
              << " accumulation " << accumulation_time << " ms | final reduce "
              << gpu.final_reduce_time_ms << " ms | center update " << gpu.update_time_ms
              << " ms | D2H " << gpu.download_time_ms << " ms | connectivity "
              << gpu.connectivity_time_ms << " ms\n"
              << "Pipeline: " << gpu.pipeline_time_ms << " ms | image processing (Lab/grid + pipeline): "
              << gpu.image_processing_time_ms << " ms | total execution: "
              << gpu.execution_time_ms << " ms\n"
              << "===========================================\n";
}

// Compare labels before and after the shared connectivity pass.
void printValidation(void printValidation(const GSLICRCPUResult& cpu, const GSLICRGPUResult& gpu)
{
    printAgreement("Before connectivity", compareLabelMaps(cpu.labels_before_connectivity,
                                                            gpu.labels_before_connectivity));
    printAgreement("After connectivity", compareLabelMaps(cpu.labels, gpu.labels));
    std::cout << "CPU/GPU centers: " << cpu.initialized_centers << "/" << gpu.initialized_centers
              << " | final superpixels: " << cpu.num_superpixels << "/" << gpu.num_superpixels
              << "\n";
}
}

// Parse options, run the requested gslicr path, and write visual results.
int main(int argc, char** argv)int main(int argc, char** argv)
{
    try
    {
        std::string image_path, mode = "gpu", device = "gpu", accumulation = "reference";
        bool display = true, validate = false;
        int requested = 1000, iterations = 10;
        float compactness = 10.0f;
        std::vector<std::string> positional;
        // CLI options are parsed separately from positional image/SLIC parameters.
        for (int i = 1; i < argc; ++i)        for (int i = 1; i < argc; ++i)
        {
            const std::string arg = argv[i];
            if (arg == "--no-display") { display = false; continue; }
            if (arg == "--validate") { validate = true; continue; }
            if (arg == "--list-devices") { printGPUs(); return 0; }
            if (arg == "--mode" || arg == "--device" || arg == "--accumulation")
            {
                if (++i >= argc) throw std::runtime_error("Missing value after " + arg);
                if (arg == "--mode") mode = argv[i];
                else if (arg == "--device") device = argv[i];
                else accumulation = argv[i];
            }
            else if (arg.rfind("--mode=", 0) == 0) mode = arg.substr(7);
            else if (arg.rfind("--device=", 0) == 0) device = arg.substr(9);
            else if (arg.rfind("--accumulation=", 0) == 0) accumulation = arg.substr(15);
            else if (arg == "--algorithm")
            {
                if (++i >= argc || std::string(argv[i]) != "gslicr")
                    throw std::runtime_error("Only the gslicr algorithm is available.");
            }
            else if (arg.rfind("--algorithm=", 0) == 0)
            {
                if (arg.substr(12) != "gslicr")
                    throw std::runtime_error("Only the gslicr algorithm is available.");
            }
            else if (arg.rfind("--", 0) == 0) throw std::runtime_error("Unknown option: " + arg);
            else positional.push_back(arg);
        }
        if (positional.empty())
        {
            std::cout << "Usage: SLIC_OpenCL <image> [centers] [compactness] [iterations] "
                         "[--mode cpu|gpu|both] [--device gpu|gpu:N] "
                         "[--accumulation reference|parallel] [--validate] [--no-display]\n"
                         "       SLIC_OpenCL --list-devices\n";
            return 1;
        }
        image_path = positional[0];
        if (positional.size() > 1) requested = std::stoi(positional[1]);
        if (positional.size() > 2) compactness = std::stof(positional[2]);
        if (positional.size() > 3) iterations = std::stoi(positional[3]);
        if (positional.size() > 4) throw std::runtime_error("Too many positional arguments.");
        if (mode != "cpu" && mode != "gpu" && mode != "both")
            throw std::runtime_error("--mode must be cpu, gpu or both.");
        if (accumulation != "reference" && accumulation != "parallel")
            throw std::runtime_error("--accumulation must be reference or parallel.");

        // Load the source image once; both CPU and GPU receive the same pixels.
        const cv::Mat image = cv::imread(image_path, cv::IMREAD_COLOR);        const cv::Mat image = cv::imread(image_path, cv::IMREAD_COLOR);
        if (image.empty()) throw std::runtime_error("Cannot load image: " + image_path);
        std::filesystem::create_directories("results");
        std::cout << "gslicr | image " << image.cols << " x " << image.rows
                  << " | centers " << requested << " | compactness " << compactness
                  << " | iterations " << iterations << "\n";

        GSLICRCPUResult cpu;
        GSLICRGPUResult gpu;
        const bool compare = mode == "both";
        // CPU reference path; optionally retain pre-connectivity labels for comparison.
        if (mode == "cpu" || compare)
        {
            cpu = runGSLICRCPU        if (mode == "cpu" || compare)
        {
            cpu = runGSLICRCPU(image, requested, compactness, iterations, compare, validate);
            const cv::Mat output = drawGSLICRBoundariesOnePixel(image, cpu);
            if (!cv::imwrite("results/gslicr_cpu_boundaries.png", output))
                throw std::runtime_error("Cannot save CPU result.");
            std::cout << "CPU total " << cpu.execution_time_ms << " ms | image processing "
                      << cpu.image_processing_time_ms << " ms | Lab " << cpu.lab_preprocessing_time_ms
                      << " ms | grid/centers " << cpu.grid_initialization_time_ms
                      << " ms | assignment " << cpu.assignment_time_ms << " ms | accumulation " << cpu.accumulation_time_ms
                      << " ms | update " << cpu.center_update_time_ms << " ms | connectivity "
                      << cpu.connectivity_time_ms << " ms\n";
            if (validate) printIterationDiagnostics("CPU", cpu.iteration_diagnostics);
        }
        // GPU path runs the selected accumulation implementation.
        if (mode == "gpu" || compare)
        {
            gpu = runGSLICRGPU        if (mode == "gpu" || compare)
        {
            gpu = runGSLICRGPU(image, requested, compactness, iterations,
                                      device, compare, validate, accumulation);
            const cv::Mat output = drawGSLICRBoundaries(image, gpu);
            if (!cv::imwrite("results/gslicr_gpu_boundaries.png", output))
                throw std::runtime_error("Cannot save GPU result.");
            printGPUProfile(gpu);
            if (validate) printIterationDiagnostics("GPU", gpu.iteration_diagnostics);
            if (compare) printValidation(cpu, gpu);
        }
        // Visualization is outside algorithm timings.
        if (display)
        {
            cv::imshow        if (display)
        {
            cv::imshow("Input image", image);
            if (mode == "cpu" || compare)
                cv::imshow("gslicr CPU", drawGSLICRBoundariesOnePixel(image, cpu));
            if (mode == "gpu" || compare)
                cv::imshow("gslicr GPU", drawGSLICRBoundaries(image, gpu));
            cv::waitKey(0);
        }
    }
    catch (const std::exception& error)
    {
        std::cerr << "ERROR: " << error.what() << "\n";
        return 1;
    }
    return 0;
}
