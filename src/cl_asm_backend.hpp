#pragma once

#define CL_TARGET_OPENCL_VERSION 210
#include <CL/cl.h>

#include "common.hpp"

namespace rforge {

#define CL_CHECK(err, msg) do { \
    cl_int _e = (err); \
    if (_e != CL_SUCCESS) { \
        throw std::runtime_error(std::string("OpenCL error ") + std::to_string(_e) + " at " + (msg)); \
    } \
} while (0)

class OpenCLAsmBackend {
public:
    HMODULE dll = nullptr;

    using pfn_clGetPlatformIDs = cl_int (CL_API_CALL *)(cl_uint, cl_platform_id*, cl_uint*);
    using pfn_clGetDeviceIDs = cl_int (CL_API_CALL *)(cl_platform_id, cl_device_type, cl_uint, cl_device_id*, cl_uint*);
    using pfn_clGetDeviceInfo = cl_int (CL_API_CALL *)(cl_device_id, cl_device_info, size_t, void*, size_t*);
    using pfn_clCreateContext = cl_context (CL_API_CALL *)(const cl_context_properties*, cl_uint, const cl_device_id*, void (CL_CALLBACK *)(const char*, const void*, size_t, void*), void*, cl_int*);
    using pfn_clCreateCommandQueue = cl_command_queue (CL_API_CALL *)(cl_context, cl_device_id, cl_command_queue_properties, cl_int*);
    using pfn_clCreateBuffer = cl_mem (CL_API_CALL *)(cl_context, cl_mem_flags, size_t, void*, cl_int*);
    using pfn_clReleaseMemObject = cl_int (CL_API_CALL *)(cl_mem);
    using pfn_clEnqueueWriteBuffer = cl_int (CL_API_CALL *)(cl_command_queue, cl_mem, cl_bool, size_t, size_t, const void*, cl_uint, const cl_event*, cl_event*);
    using pfn_clEnqueueReadBuffer = cl_int (CL_API_CALL *)(cl_command_queue, cl_mem, cl_bool, size_t, size_t, void*, cl_uint, const cl_event*, cl_event*);
    using pfn_clEnqueueCopyBuffer = cl_int (CL_API_CALL *)(cl_command_queue, cl_mem, cl_mem, size_t, size_t, size_t, cl_uint, const cl_event*, cl_event*);
    using pfn_clCreateProgramWithSource = cl_program (CL_API_CALL *)(cl_context, cl_uint, const char**, const size_t*, cl_int*);
    using pfn_clCreateProgramWithBinary = cl_program (CL_API_CALL *)(cl_context, cl_uint, const cl_device_id*, const size_t*, const unsigned char**, cl_int*, cl_int*);
    using pfn_clBuildProgram = cl_int (CL_API_CALL *)(cl_program, cl_uint, const cl_device_id*, const char*, void (CL_CALLBACK *)(cl_program, void*), void*);
    using pfn_clGetProgramBuildInfo = cl_int (CL_API_CALL *)(cl_program, cl_device_id, cl_program_build_info, size_t, void*, size_t*);
    using pfn_clReleaseProgram = cl_int (CL_API_CALL *)(cl_program);
    using pfn_clCreateKernel = cl_kernel (CL_API_CALL *)(cl_program, const char*, cl_int*);
    using pfn_clReleaseKernel = cl_int (CL_API_CALL *)(cl_kernel);
    using pfn_clSetKernelArg = cl_int (CL_API_CALL *)(cl_kernel, cl_uint, size_t, const void*);
    using pfn_clEnqueueNDRangeKernel = cl_int (CL_API_CALL *)(cl_command_queue, cl_kernel, cl_uint, const size_t*, const size_t*, const size_t*, cl_uint, const cl_event*, cl_event*);
    using pfn_clFinish = cl_int (CL_API_CALL *)(cl_command_queue);
    using pfn_clFlush = cl_int (CL_API_CALL *)(cl_command_queue);
    using pfn_clReleaseCommandQueue = cl_int (CL_API_CALL *)(cl_command_queue);
    using pfn_clReleaseContext = cl_int (CL_API_CALL *)(cl_context);

    pfn_clGetPlatformIDs fnGetPlatformIDs = nullptr;
    pfn_clGetDeviceIDs fnGetDeviceIDs = nullptr;
    pfn_clGetDeviceInfo fnGetDeviceInfo = nullptr;
    pfn_clCreateContext fnCreateContext = nullptr;
    pfn_clCreateCommandQueue fnCreateCommandQueue = nullptr;
    pfn_clCreateBuffer fnCreateBuffer = nullptr;
    pfn_clReleaseMemObject fnReleaseMemObject = nullptr;
    pfn_clEnqueueWriteBuffer fnEnqueueWriteBuffer = nullptr;
    pfn_clEnqueueReadBuffer fnEnqueueReadBuffer = nullptr;
    pfn_clEnqueueCopyBuffer fnEnqueueCopyBuffer = nullptr;
    pfn_clCreateProgramWithSource fnCreateProgramWithSource = nullptr;
    pfn_clCreateProgramWithBinary fnCreateProgramWithBinary = nullptr;
    pfn_clBuildProgram fnBuildProgram = nullptr;
    pfn_clGetProgramBuildInfo fnGetProgramBuildInfo = nullptr;
    pfn_clReleaseProgram fnReleaseProgram = nullptr;
    pfn_clCreateKernel fnCreateKernel = nullptr;
    pfn_clReleaseKernel fnReleaseKernel = nullptr;
    pfn_clSetKernelArg fnSetKernelArg = nullptr;
    pfn_clEnqueueNDRangeKernel fnEnqueueNDRangeKernel = nullptr;
    pfn_clFinish fnFinish = nullptr;
    pfn_clFlush fnFlush = nullptr;
    pfn_clReleaseCommandQueue fnReleaseCommandQueue = nullptr;
    pfn_clReleaseContext fnReleaseContext = nullptr;

    cl_device_id device = nullptr;
    cl_context context = nullptr;
    cl_command_queue queue = nullptr;
    std::string device_name;
    std::string arch_name;

    OpenCLAsmBackend() { init(); }
    ~OpenCLAsmBackend() { shutdown(); }
    OpenCLAsmBackend(const OpenCLAsmBackend&) = delete;
    OpenCLAsmBackend& operator=(const OpenCLAsmBackend&) = delete;

    template <typename T>
    T load(const char* name) {
        auto p = reinterpret_cast<T>(GetProcAddress(dll, name));
        if (!p) throw std::runtime_error(std::string("Missing OpenCL symbol: ") + name);
        return p;
    }

    std::string dev_str(cl_device_id d, cl_device_info info) {
        size_t sz = 0;
        if (fnGetDeviceInfo(d, info, 0, nullptr, &sz) != CL_SUCCESS || sz == 0) return {};
        std::string s(sz, '\0');
        fnGetDeviceInfo(d, info, sz, s.data(), nullptr);
        while (!s.empty() && s.back() == '\0') s.pop_back();
        return s;
    }

    void init() {
        dll = LoadLibraryA("OpenCL.dll");
        if (!dll) throw std::runtime_error("Failed to load OpenCL.dll");
        fnGetPlatformIDs = load<pfn_clGetPlatformIDs>("clGetPlatformIDs");
        fnGetDeviceIDs = load<pfn_clGetDeviceIDs>("clGetDeviceIDs");
        fnGetDeviceInfo = load<pfn_clGetDeviceInfo>("clGetDeviceInfo");
        fnCreateContext = load<pfn_clCreateContext>("clCreateContext");
        fnCreateCommandQueue = load<pfn_clCreateCommandQueue>("clCreateCommandQueue");
        fnCreateBuffer = load<pfn_clCreateBuffer>("clCreateBuffer");
        fnReleaseMemObject = load<pfn_clReleaseMemObject>("clReleaseMemObject");
        fnEnqueueWriteBuffer = load<pfn_clEnqueueWriteBuffer>("clEnqueueWriteBuffer");
        fnEnqueueReadBuffer = load<pfn_clEnqueueReadBuffer>("clEnqueueReadBuffer");
        fnEnqueueCopyBuffer = load<pfn_clEnqueueCopyBuffer>("clEnqueueCopyBuffer");
        fnCreateProgramWithSource = load<pfn_clCreateProgramWithSource>("clCreateProgramWithSource");
        fnCreateProgramWithBinary = load<pfn_clCreateProgramWithBinary>("clCreateProgramWithBinary");
        fnBuildProgram = load<pfn_clBuildProgram>("clBuildProgram");
        fnGetProgramBuildInfo = load<pfn_clGetProgramBuildInfo>("clGetProgramBuildInfo");
        fnReleaseProgram = load<pfn_clReleaseProgram>("clReleaseProgram");
        fnCreateKernel = load<pfn_clCreateKernel>("clCreateKernel");
        fnReleaseKernel = load<pfn_clReleaseKernel>("clReleaseKernel");
        fnSetKernelArg = load<pfn_clSetKernelArg>("clSetKernelArg");
        fnEnqueueNDRangeKernel = load<pfn_clEnqueueNDRangeKernel>("clEnqueueNDRangeKernel");
        fnFinish = load<pfn_clFinish>("clFinish");
        fnFlush = load<pfn_clFlush>("clFlush");
        fnReleaseCommandQueue = load<pfn_clReleaseCommandQueue>("clReleaseCommandQueue");
        fnReleaseContext = load<pfn_clReleaseContext>("clReleaseContext");

        cl_uint np = 0;
        CL_CHECK(fnGetPlatformIDs(0, nullptr, &np), "clGetPlatformIDs count");
        std::vector<cl_platform_id> plats(np);
        CL_CHECK(fnGetPlatformIDs(np, plats.data(), nullptr), "clGetPlatformIDs");

        cl_ulong best_vram = 0;
        for (auto p : plats) {
            cl_uint nd = 0;
            if (fnGetDeviceIDs(p, CL_DEVICE_TYPE_GPU, 0, nullptr, &nd) != CL_SUCCESS || nd == 0) continue;
            std::vector<cl_device_id> devs(nd);
            fnGetDeviceIDs(p, CL_DEVICE_TYPE_GPU, nd, devs.data(), nullptr);
            for (auto d : devs) {
                cl_uint vid = 0;
                cl_ulong vram = 0;
                fnGetDeviceInfo(d, CL_DEVICE_VENDOR_ID, sizeof(vid), &vid, nullptr);
                fnGetDeviceInfo(d, CL_DEVICE_GLOBAL_MEM_SIZE, sizeof(vram), &vram, nullptr);
                if (vid != 0x1002) continue;
                std::string arch = dev_str(d, CL_DEVICE_NAME);
                std::string board = dev_str(d, 0x4038); // CL_DEVICE_BOARD_NAME_AMD
                if (arch == "gfx1201" || board.find("9070") != std::string::npos || vram > best_vram) {
                    device = d;
                    arch_name = arch;
                    device_name = board.empty() ? arch : board;
                    best_vram = vram;
                    if (arch == "gfx1201") break;
                }
            }
            if (arch_name == "gfx1201") break;
        }
        if (!device) throw std::runtime_error("No AMD OpenCL GPU found");

        cl_int err = 0;
        context = fnCreateContext(nullptr, 1, &device, nullptr, nullptr, &err);
        CL_CHECK(err, "clCreateContext");
        queue = fnCreateCommandQueue(context, device, 0, &err);
        CL_CHECK(err, "clCreateCommandQueue");
    }

    void shutdown() {
        if (queue) { fnFinish(queue); fnReleaseCommandQueue(queue); queue = nullptr; }
        if (context) { fnReleaseContext(context); context = nullptr; }
        if (dll) { FreeLibrary(dll); dll = nullptr; }
    }

    cl_mem alloc(size_t bytes, cl_mem_flags flags = CL_MEM_READ_WRITE) {
        cl_int err = 0;
        cl_mem m = fnCreateBuffer(context, flags, std::max<size_t>(bytes, 16), nullptr, &err);
        CL_CHECK(err, "clCreateBuffer");
        return m;
    }

    void upload(cl_mem buf, const void* data, size_t bytes, size_t offset = 0) {
        CL_CHECK(fnEnqueueWriteBuffer(queue, buf, CL_TRUE, offset, bytes, data, 0, nullptr, nullptr), "clEnqueueWriteBuffer");
    }

    void download(cl_mem buf, void* data, size_t bytes, size_t offset = 0) {
        CL_CHECK(fnEnqueueReadBuffer(queue, buf, CL_TRUE, offset, bytes, data, 0, nullptr, nullptr), "clEnqueueReadBuffer");
    }

    cl_program load_elf_binary(const fs::path& elf_path) {
        auto bytes = read_file_bytes(elf_path);
        const unsigned char* ptr = bytes.data();
        size_t len = bytes.size();
        cl_int bin_status = 0, err = 0;
        cl_program prog = fnCreateProgramWithBinary(context, 1, &device, &len, &ptr, &bin_status, &err);
        CL_CHECK(bin_status, "clCreateProgramWithBinary status");
        CL_CHECK(err, "clCreateProgramWithBinary");
        err = fnBuildProgram(prog, 1, &device, "", nullptr, nullptr);
        if (err != CL_SUCCESS) {
            size_t log_sz = 0;
            fnGetProgramBuildInfo(prog, device, CL_PROGRAM_BUILD_LOG, 0, nullptr, &log_sz);
            std::string log(log_sz, '\0');
            if (log_sz) fnGetProgramBuildInfo(prog, device, CL_PROGRAM_BUILD_LOG, log_sz, log.data(), nullptr);
            throw std::runtime_error("OpenCL binary build failed: " + log);
        }
        return prog;
    }

    cl_program build_source(const fs::path& cl_path, const std::string& options = "-cl-std=CL1.2") {
        std::string src = read_file_text(cl_path);
        const char* p = src.c_str();
        size_t len = src.size();
        cl_int err = 0;
        cl_program prog = fnCreateProgramWithSource(context, 1, &p, &len, &err);
        CL_CHECK(err, "clCreateProgramWithSource");
        err = fnBuildProgram(prog, 1, &device, options.c_str(), nullptr, nullptr);
        if (err != CL_SUCCESS) {
            size_t log_sz = 0;
            fnGetProgramBuildInfo(prog, device, CL_PROGRAM_BUILD_LOG, 0, nullptr, &log_sz);
            std::string log(log_sz, '\0');
            if (log_sz) fnGetProgramBuildInfo(prog, device, CL_PROGRAM_BUILD_LOG, log_sz, log.data(), nullptr);
            throw std::runtime_error("OpenCL source build failed:\n" + log);
        }
        return prog;
    }

    cl_kernel make_kernel(cl_program prog, const char* name) {
        cl_int err = 0;
        cl_kernel k = fnCreateKernel(prog, name, &err);
        CL_CHECK(err, std::string("clCreateKernel(") + name + ")");
        return k;
    }

    template <typename T>
    void set_arg(cl_kernel k, cl_uint idx, const T& val) {
        CL_CHECK(fnSetKernelArg(k, idx, sizeof(T), &val), "clSetKernelArg");
    }

    void dispatch_1d(cl_kernel k, size_t global_x, size_t local_x = 0) {
        const size_t* l = (local_x > 0) ? &local_x : nullptr;
        CL_CHECK(fnEnqueueNDRangeKernel(queue, k, 1, nullptr, &global_x, l, 0, nullptr, nullptr), "clEnqueueNDRangeKernel(1D)");
    }

    void dispatch_2d(cl_kernel k, size_t gx, size_t gy) {
        size_t g[2] = {gx, gy};
        CL_CHECK(fnEnqueueNDRangeKernel(queue, k, 2, nullptr, g, nullptr, 0, nullptr, nullptr), "clEnqueueNDRangeKernel(2D)");
    }

    void finish() { CL_CHECK(fnFinish(queue), "clFinish"); }
};

} // namespace rforge
