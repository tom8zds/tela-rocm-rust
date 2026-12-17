// Query the runtime's actual HIP ordinals without creating a context on each
// adapter. Keep the SDK-specific hipDeviceProp_t layout on the C++ side.
#include <hip/hip_runtime.h>
#include <cstdio>
#include <cstring>

extern "C" int tela_hip_device_info(int device, char* arch, size_t capacity, size_t* total, unsigned char* luid) {
    hipDeviceProp_t props{};
    const hipError_t rc = hipGetDeviceProperties(&props, device);
    if (rc != hipSuccess) return static_cast<int>(rc);
    std::snprintf(arch, capacity, "%s", props.gcnArchName);
    *total = props.totalGlobalMem;
    // Windows GPU Adapter Memory counters use a WDDM LUID, not the HIP
    // ordinal. Non-Windows and unsupported drivers report no identifier.
    std::memset(luid, 0, 8);
#ifdef _WIN32
    static_assert(sizeof(props.luid) == 8);
    std::memcpy(luid, props.luid, 8);
#endif
    return 0;
}
