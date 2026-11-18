#include "slic_cpu.h"
#include "slic_opencl.h"
#include "opencl_manager.h"
#include <opencv2/opencv.hpp>
#include <filesystem>
#include <algorithm>
#include <iostream>
#include <stdexcept>
#include <string>
#include <vector>
#include <unordered_map>

int main(int argc, char **argv)
{
    try
    {
        std::string path, mode = "gpu", device = "gpu";
        int nsp = 1000, iters = 10;
        float compact = 10.f;
        std::vector<std::string> positional;
        for (int i = 1; i < argc; ++i)
        {
            std::string a = argv[i];
            if (a == "--list-devices")
            {
                printOpenCLGPUs();
                return 0;
            }
            if (a == "--device" || a == "--mode")
            {
                if (++i >= argc)
                    throw std::runtime_error("Missing value after " + a);
                (a == "--device" ? device : mode) = argv[i];
            }
            else if (a.rfind("--device=", 0) == 0)
                device = a.substr(9);
            else if (a.rfind("--mode=", 0) == 0)
                mode = a.substr(7);
            else if (a.rfind("--", 0) == 0)
                throw std::runtime_error("Unknown option: " + a);
            else
                positional.push_back(a);
        }
        if (positional.empty())
        {
            std::cout << "Usage: SLIC_OpenCL <image_path> [num_superpixels] [compactness] [iterations] [--mode cpu|gpu|both] [--device gpu|gpu:N]\n       SLIC_OpenCL --list-devices\n";
            return 1;
        }
        path = positional[0];
        if (positional.size() > 1)
            nsp = std::stoi(positional[1]);
        if (positional.size() > 2)
            compact = std::stof(positional[2]);
        if (positional.size() > 3)
            iters = std::stoi(positional[3]);
        if (positional.size() > 4)
            throw std::runtime_error("Too many positional arguments.");
        if (mode != "cpu" && mode != "gpu" && mode != "both")
            throw std::runtime_error("--mode must be cpu, gpu or both.");
        cv::Mat image = cv::imread(path, cv::IMREAD_COLOR);
        if (image.empty())
            throw std::runtime_error("Cannot load image: " + path);
        std::cout << "Image: " << image.cols << " x " << image.rows << "\nRequested superpixels: " << nsp << " | Compactness: " << compact << " | Iterations: " << iters << "\n";
        std::filesystem::create_directories("results");
        SLICResult cpu;
        SLICGPUResult gpu;
        if (mode == "cpu" || mode == "both")
        {
            cpu = runSLICCPU(image, nsp, compact, iters);
            auto vis = drawSLICBoundaries(image, cpu);
            if (!cv::imwrite("results/slic_cpu_boundaries.png", vis))
                throw std::runtime_error("Cannot save CPU visualization.");
            std::cout << "CPU total: " << cpu.execution_time_ms << " ms | Connectivity: " << cpu.connectivity_time_ms << " ms | Connected superpixels: " << cpu.num_superpixels << "\n";
        }
        if (mode == "gpu" || mode == "both")
        {
            gpu = runSLICOpenCL(image, nsp, compact, iters, device);
            auto vis = drawSLICBoundaries(image, gpu);
            if (!cv::imwrite("results/slic_gpu_boundaries.png", vis))
                throw std::runtime_error("Cannot save GPU visualization.");
            std::cout << "GPU kernel time (OpenCL event sum): " << gpu.kernel_time_ms << " ms\nHost to device: " << gpu.upload_time_ms << " ms | Device to host: " << gpu.download_time_ms << " ms\nCPU connectivity: " << gpu.connectivity_time_ms << " ms | Reassigned pixels: " << gpu.reassigned_pixels << "\nComplete GPU pipeline: " << gpu.pipeline_time_ms << " ms | Connected superpixels: " << gpu.num_superpixels << "\nOutput: results/slic_gpu_boundaries.png\n";
            if (mode == "both")
            {
                std::unordered_map<int, std::unordered_map<int, size_t>> overlaps;
                for (size_t i = 0; i < cpu.labels.size(); ++i)
                    ++overlaps[gpu.labels[i]][cpu.labels[i]];
                size_t matched = 0;
                for (const auto &row : overlaps)
                {
                    size_t best = 0;
                    for (const auto &cell : row.second)
                        best = std::max(best, cell.second);
                    matched += best;
                }
                std::cout << "Label agreement after per-GPU-label best-match remapping: " << 100.0 * matched / cpu.labels.size() << "%\n";
            }
        }
        cv::imshow("Input image", image);
        if (mode == "cpu" || mode == "both")
            cv::imshow("SLIC CPU", drawSLICBoundaries(image, cpu));
        if (mode == "gpu" || mode == "both")
            cv::imshow("SLIC GPU", drawSLICBoundaries(image, gpu));
        cv::waitKey(0);
    }
    catch (const std::exception &e)
    {
        std::cerr << "ERROR: " << e.what() << "\n";
        return 1;
    }
    return 0;
}
