#pragma once

#define CL_TARGET_OPENCL_VERSION 120
#include <CL/cl.h>
#include <string>
#include <vector>

// Snapshot of a discovered GPU plus the properties needed for diagnostics and
// allocation/work-size checks. Enumeration requests GPU type only, so CPU
// OpenCL platforms are never used as GPU fallbacks.
// Queried GPU properties used for selection, diagnostics, and launch limits.
struct GPUDeviceInfo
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

// Returns devices in platform/device enumeration order; gpu:N uses this order.
std::vector<GPUDeviceInfo> discoverGPUs();
// Prints discovered GPU and platform names, versions, memory, and work limits.
void printGPUs();
// Selects the first GPU for "gpu" or the requested zero-based gpu:N index.
// Missing explicit indices throw; selection never silently changes devices.
GPUDeviceInfo selectGPU(const std::string &selector);
// Loads runtime OpenCL C source from the supplied project-relative path.
std::string loadKernelSource(const std::string &path);
