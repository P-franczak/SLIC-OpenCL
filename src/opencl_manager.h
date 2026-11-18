#pragma once

#define CL_TARGET_OPENCL_VERSION 120
#include <CL/cl.h>
#include <string>
#include <vector>

struct OpenCLDeviceInfo
{
    cl_platform_id platform = nullptr;
    cl_device_id device = nullptr;
    std::string platform_name, platform_vendor, device_name, device_vendor;
    std::string device_version, opencl_c_version;
    cl_ulong global_memory = 0, max_allocation = 0;
    cl_ulong local_memory = 0;
    size_t max_work_group = 0;
    cl_uint max_work_item_dimensions = 0;
    std::vector<size_t> max_work_item_sizes;
};

std::vector<OpenCLDeviceInfo> discoverOpenCLGPUs();
void printOpenCLGPUs();
OpenCLDeviceInfo selectOpenCLGPU(const std::string &selector);
std::string readOpenCLKernel(const std::string &path);
