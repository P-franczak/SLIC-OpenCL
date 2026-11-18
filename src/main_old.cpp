
#include <iostream>
#include <fstream>
#include <vector>
#include <string>
#include <chrono>
#include <stdexcept>

#include <CL/cl.h>
#include <opencv2/opencv.hpp>

#define CHECK_CL(err) \
    if (err != CL_SUCCESS) { \
        throw std::runtime_error( \
            "OpenCL error: " + std::to_string(err)); \
    }

std::string readKernel(const std::string& path)
{
    std::ifstream file(path);

    if (!file.is_open())
        throw std::runtime_error("Cannot open kernel: " + path);

    return std::string(
        (std::istreambuf_iterator<char>(file)),
        std::istreambuf_iterator<char>()
    );
}

int main(int argc, char** argv)
{
    try
    {
        // ------------------------------------------------
        // 1. Wczytanie obrazu
        // ------------------------------------------------

        if (argc < 2)
        {
            std::cout << "Usage: SLIC_OpenCL <image_path>\n";
            return 1;
        }

        cv::Mat image = cv::imread(argv[1], cv::IMREAD_COLOR);

        if (image.empty())
            throw std::runtime_error("Cannot load input image.");

        const int width = image.cols;
        const int height = image.rows;

        std::cout << "Image: "
                  << width << " x " << height << "\n";

        // OpenCV przechowuje kanały jako BGR.
        // Konwertujemy je do RGB.
        cv::Mat rgb;
        cv::cvtColor(image, rgb, cv::COLOR_BGR2RGB);

        const size_t image_size = width * height * 3;

        // ------------------------------------------------
        // 2. Wybór platformy AMD
        // ------------------------------------------------

        cl_int err;

        cl_uint num_platforms = 0;
        CHECK_CL(clGetPlatformIDs(
            0, nullptr, &num_platforms));

        std::vector<cl_platform_id> platforms(num_platforms);

        CHECK_CL(clGetPlatformIDs(
            num_platforms, platforms.data(), nullptr));

        cl_platform_id platform = nullptr;

        for (auto p : platforms)
        {
            char vendor[256] = {};

            clGetPlatformInfo(
                p,
                CL_PLATFORM_VENDOR,
                sizeof(vendor),
                vendor,
                nullptr
            );

            std::string vendor_name(vendor);

            if (vendor_name.find("Advanced Micro Devices")
                != std::string::npos)
            {
                platform = p;
                break;
            }
        }

        if (!platform)
            throw std::runtime_error("AMD OpenCL platform not found.");

        std::cout << "Selected platform: AMD\n";

        // ------------------------------------------------
        // 3. Wybór urządzenia GPU
        // ------------------------------------------------

        cl_device_id device = nullptr;

        CHECK_CL(clGetDeviceIDs(
            platform,
            CL_DEVICE_TYPE_GPU,
            1,
            &device,
            nullptr
        ));

        char device_name[256] = {};

        clGetDeviceInfo(
            device,
            CL_DEVICE_NAME,
            sizeof(device_name),
            device_name,
            nullptr
        );

        std::cout << "GPU: " << device_name << "\n";

        // ------------------------------------------------
        // 4. Utworzenie kontekstu i kolejki
        // ------------------------------------------------

        cl_context context = clCreateContext(
            nullptr, 1, &device, nullptr, nullptr, &err
        );
        CHECK_CL(err);

        cl_command_queue queue = clCreateCommandQueue(
            context, device, 0, &err
        );
        CHECK_CL(err);

        // ------------------------------------------------
        // 5. Wczytanie i kompilacja kernela
        // ------------------------------------------------

        std::string kernel_source =
            readKernel("kernels/median_filter.cl");

        const char* source = kernel_source.c_str();
        const size_t source_size = kernel_source.size();

        cl_program program = clCreateProgramWithSource(
            context, 1, &source, &source_size, &err
        );
        CHECK_CL(err);

        err = clBuildProgram(
            program, 1, &device, nullptr, nullptr, nullptr
        );

        if (err != CL_SUCCESS)
        {
            size_t log_size = 0;

            clGetProgramBuildInfo(
                program, device, CL_PROGRAM_BUILD_LOG,
                0, nullptr, &log_size
            );

            std::vector<char> log(log_size);

            clGetProgramBuildInfo(
                program, device, CL_PROGRAM_BUILD_LOG,
                log_size, log.data(), nullptr
            );

            std::cerr << log.data() << "\n";

            throw std::runtime_error("Kernel compilation failed.");
        }

        cl_kernel kernel = clCreateKernel(
            program, "median_filter", &err
        );
        CHECK_CL(err);

        // ------------------------------------------------
        // 6. Bufory GPU
        // ------------------------------------------------

        cl_mem input_buffer = clCreateBuffer(
            context,
            CL_MEM_READ_ONLY | CL_MEM_COPY_HOST_PTR,
            image_size,
            rgb.data,
            &err
        );
        CHECK_CL(err);

        cl_mem output_buffer = clCreateBuffer(
            context,
            CL_MEM_WRITE_ONLY,
            image_size,
            nullptr,
            &err
        );
        CHECK_CL(err);

        // ------------------------------------------------
        // 7. Argumenty kernela
        // ------------------------------------------------

        CHECK_CL(clSetKernelArg(
            kernel, 0, sizeof(cl_mem), &input_buffer));

        CHECK_CL(clSetKernelArg(
            kernel, 1, sizeof(cl_mem), &output_buffer));

        CHECK_CL(clSetKernelArg(
            kernel, 2, sizeof(int), &width));

        CHECK_CL(clSetKernelArg(
            kernel, 3, sizeof(int), &height));

        // ------------------------------------------------
        // 8. Uruchomienie kernela
        // ------------------------------------------------

        size_t global_size[2] = {
            static_cast<size_t>(width),
            static_cast<size_t>(height)
        };

        auto start = std::chrono::high_resolution_clock::now();

        CHECK_CL(clEnqueueNDRangeKernel(
            queue,
            kernel,
            2,
            nullptr,
            global_size,
            nullptr,
            0,
            nullptr,
            nullptr
        ));

        CHECK_CL(clFinish(queue));

        auto stop = std::chrono::high_resolution_clock::now();

        double kernel_time =
            std::chrono::duration<double, std::milli>(
                stop - start
            ).count();

        // ------------------------------------------------
        // 9. Pobranie wyniku
        // ------------------------------------------------

        cv::Mat result_rgb(height, width, CV_8UC3);

        CHECK_CL(clEnqueueReadBuffer(
            queue,
            output_buffer,
            CL_TRUE,
            0,
            image_size,
            result_rgb.data,
            0,
            nullptr,
            nullptr
        ));

        cv::Mat result_bgr;
        cv::cvtColor(
            result_rgb,
            result_bgr,
            cv::COLOR_RGB2BGR
        );

        // ------------------------------------------------
        // 10. Zapis i wyświetlenie wyniku
        // ------------------------------------------------

        if (!cv::imwrite("results/median_result.png", result_bgr))
            throw std::runtime_error("Cannot save output image.");

        std::cout << "Median filter completed.\n";
        std::cout << "Kernel execution time: "
                  << kernel_time << " ms\n";

        cv::imshow("Input image", image);
        cv::imshow("Median filter - GPU", result_bgr);

        cv::waitKey(0);

        // ------------------------------------------------
        // 11. Zwolnienie zasobow
        // ------------------------------------------------

        clReleaseMemObject(input_buffer);
        clReleaseMemObject(output_buffer);

        clReleaseKernel(kernel);
        clReleaseProgram(program);

        clReleaseCommandQueue(queue);
        clReleaseContext(context);

    }
    catch (const std::exception& e)
    {
        std::cerr << "ERROR: " << e.what() << "\n";
        return 1;
    }

    return 0;
}
