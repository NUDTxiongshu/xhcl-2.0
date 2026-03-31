#include "../../include/ascend/ops.h"
#include "stdio.h"
#include <vector>
#include <cmath>

namespace ascend_base
{
int64_t GetShapeSize(const std::vector<int64_t>& shape) {
  int64_t shape_size = 1;
  for (auto i : shape) {
    shape_size *= i;
  }
  return shape_size;
}

template <typename T>
void CreateAclTensor(const T* hostData, const std::vector<int64_t>& shape, void** deviceAddr,
                    aclDataType dataType, aclTensor** tensor) {
  auto size = GetShapeSize(shape) * sizeof(T);
  auto ret = aclrtMalloc(deviceAddr, size, ACL_MEM_MALLOC_HUGE_FIRST);
  
  ret = aclrtMemcpy(*deviceAddr, size, hostData, size, ACL_MEMCPY_HOST_TO_DEVICE);
  
  std::vector<int64_t> strides(shape.size(), 1);
  for (int64_t i = shape.size() - 2; i >= 0; i--) {
    strides[i] = shape[i + 1] * strides[i + 1];
  }

  *tensor = aclCreateTensor(shape.data(), shape.size(), dataType, strides.data(), 0, aclFormat::ACL_FORMAT_ND,
                            shape.data(), shape.size(), *deviceAddr);
}


void gemm_ascend(const float* A, float* C,
                const float* B, int M, int N, int K) {
    int32_t deviceId = 0;
    aclInit(nullptr);
    aclrtSetDevice(deviceId);
    aclrtStream stream;
    aclrtCreateStream(&stream);

    std::vector<int64_t> AShape = {M, K};
    std::vector<int64_t> BShape = {K, N};
    std::vector<int64_t> CShape = {M, N};
    std::vector<int64_t> outShape = {M, N};
    void* ADeviceAddr = nullptr;
    void* BDeviceAddr = nullptr;
    void* CDeviceAddr = nullptr;
    void* outDeviceAddr = nullptr;
    aclTensor* dA = nullptr;
    aclTensor* dB = nullptr;
    aclTensor* dC = nullptr;
    aclTensor* dout = nullptr;

    float alpha = 1.0f;
    float beta = 2.0f;
    int64_t transA = 0;
    int64_t transB = 0;
    int8_t cubeMathType = 1;

    CreateAclTensor(A, AShape, &ADeviceAddr, aclDataType::ACL_FLOAT, &dA);
    CreateAclTensor(B, BShape, &BDeviceAddr, aclDataType::ACL_FLOAT, &dB);
    CreateAclTensor(C, CShape, &CDeviceAddr, aclDataType::ACL_FLOAT, &dC);
    CreateAclTensor(C, outShape, &outDeviceAddr, aclDataType::ACL_FLOAT, &dout);

    uint64_t workspaceSize = 0;
    aclOpExecutor* executor;

    aclnnGemmGetWorkspaceSize(dA, dB, dC, alpha, beta, transA, transB, dout, cubeMathType, &workspaceSize, &executor);

    void* workspaceAddr = nullptr;
    if (workspaceSize > 0) {
        aclrtMalloc(&workspaceAddr, workspaceSize, ACL_MEM_MALLOC_HUGE_FIRST);
    }

    aclnnGemm(workspaceAddr, workspaceSize, executor, stream);

    aclrtSynchronizeStream(stream);

    auto size = GetShapeSize(outShape);

    aclrtMemcpy(C, size * sizeof(float), outDeviceAddr, size * sizeof(float),
                        ACL_MEMCPY_DEVICE_TO_HOST);

    aclDestroyTensor(dA);
    aclDestroyTensor(dB);
    aclDestroyTensor(dC);
    aclDestroyTensor(dout);

    aclrtFree(ADeviceAddr);
    aclrtFree(BDeviceAddr);
    aclrtFree(CDeviceAddr);
    aclrtFree(outDeviceAddr);
    if (workspaceSize > 0) {
        aclrtFree(workspaceAddr);
    }
    aclrtDestroyStream(stream);
    aclrtResetDevice(deviceId);
    aclFinalize();
}

void rmsnorm_ascend(
    const float *d_input,
    const float *d_gamma,
    float *d_output,
    float epsilon,
    int n, int c)
{
    int32_t deviceId = 0;
    aclInit(nullptr);
    aclrtSetDevice(deviceId);
    aclrtStream stream;
    aclrtCreateStream(&stream);

    std::vector<int64_t> xShape = {n, c};
    std::vector<int64_t> gammaShape = {c};
    std::vector<int64_t> yShape = {n, c};
    std::vector<int64_t> rstdShape = {n, 1};

    std::vector<float> rstdHostData(n, 0.0f);
    
    void *xDev = nullptr, *gammaDev = nullptr, *yDev = nullptr, *rstdDev = nullptr;
    aclTensor *x = nullptr, *gamma = nullptr, *y = nullptr, *rstd = nullptr;
    CreateAclTensor(d_input, xShape, &xDev, aclDataType::ACL_FLOAT, &x);
    CreateAclTensor(d_gamma, gammaShape, &gammaDev, aclDataType::ACL_FLOAT, &gamma);
    CreateAclTensor(d_output, yShape, &yDev, aclDataType::ACL_FLOAT, &y);
    CreateAclTensor(rstdHostData.data(), rstdShape, &rstdDev, aclDataType::ACL_FLOAT, &rstd);

    uint64_t workspaceSize = 0;
    aclOpExecutor* executor;
    aclnnRmsNormGetWorkspaceSize(x, gamma, epsilon, y, rstd, &workspaceSize, &executor);

    void* workspace = nullptr;
    if (workspaceSize > 0) {
        aclrtMalloc(&workspace, workspaceSize, ACL_MEM_MALLOC_HUGE_FIRST);
    }

    aclnnRmsNorm(workspace, workspaceSize, executor, stream);

    aclrtSynchronizeStream(stream);
    auto size = GetShapeSize(yShape);

    aclrtMemcpy(d_output, size * sizeof(float),
                        yDev, size * sizeof(float), ACL_MEMCPY_DEVICE_TO_HOST);

    aclDestroyTensor(x);
    aclDestroyTensor(gamma);
    aclDestroyTensor(y);
    aclDestroyTensor(rstd);
    aclrtFree(xDev);
    aclrtFree(gammaDev);
    aclrtFree(yDev);
    aclrtFree(rstdDev);
    if (workspace) aclrtFree(workspace);
    aclrtDestroyStream(stream);
    aclrtResetDevice(deviceId);
    aclFinalize();
    
}


}
