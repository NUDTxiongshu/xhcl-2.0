# PERFDNN开发指南

## 一、开发环境准备：
**英伟达开发机：192.168.1.79**

**docker创建：注意${NAME}换成需要的名字**
```
docker run -it --gpus all --name {$NAME} -v /data:/data thebloke/ubuntu2204-cuda120-venv:latest /bin/bash
```
进入docker后，安装依赖工具软件vim、git、cmake、sudo、等。

## 二、DPC++编译器安装：
### 1、官网下载DPC++编译器:

[DPC++下载链接](https://www.intel.cn/content/www/cn/zh/developer/articles/tool/oneapi-standalone-components.html#dpcpp-cpp)

下载online版本，本地执行，无法执行使用chmod 777 授予执行权限，

安装过程中需要安装图形化界面，再执行.sh,
```
apt -y install ncurses-term
```
选择Accept&Install、Skip Eslipce* Next、I conset***

自动安装流程结束后一般会安装到/opt/intel/oneapi/目录下，完成安装后执行如下

脚本完成环境变量的配置。
```
source /opt/intel/oneapi/setvars.sh
```

### 2、DPC++ CUDA插件支持：
DPC++默认不支持CUDA，需要下载对应插件才能在英伟达GPU上运行，参考文档[oneAPI for NVIDIA® GPUs](https://developer.codeplay.com/products/oneapi/nvidia/2023.1.0/guides/)

CUDA插件[下载地址](https://developer.codeplay.com/products/oneapi/nvidia/download/),需要匹配当前的DPC++的版本(2024.1.0)，下载完成后也需要chmod +x后执行。  

### 3、编译器使用参考：
参考例程 test.cpp：
```
#include <CL/sycl.hpp>
#include <array>
#include <iostream>
using namespace sycl;
int main()
{
    constexpr int size = 16;
    std::array<int, size> data;

    queue Q;

    buffer B { data };

    Q.submit([&](handler& h) {
        accessor A(B, h);
        h.parallel_for(size, [=](auto& idx) {
            A[idx] = idx;
        });
    });

    host_accessor A { B };
    for (int i = 0; i < size; i++) {
        std::cout << "data[" << i << "]=" << A[i] << "\n";
    }

    for (auto const& this_platform : platform::get_platforms()) {
        std::cout << "Platform: " << this_platform.get_info<info::platform::name>() << std::endl;
        for (auto const& this_device : this_platform.get_devices()) {
            std::cout << "Device: " << this_device.get_info<info::device::name>() << std::endl;
        }
    }

    return 0;
}
```
使用如下指令编译均可得到test可执行文件,分别在INTEL CPU和NVIDIA GPU运行
```
icpx -fsycl test.cpp -o test
icpx -fsycl -fsycl-targets=nvptx64-nvidia-cuda test.cpp -o test
```

## 三、SYCL、OneDNN资料：
[SYCL™ 2020](https://registry.khronos.org/SYCL/specs/sycl-2020/html/sycl-2020.html)

[OneDNN](https://oneapi-src.github.io/oneDNN/)

## 四、PerfDNN下载编译：
安装DPC++以及CUDA支持的插件后，拉取[PerfDNN代码](https://gitee.com/PerfXLab/PerfDNN_SYCL)

代码目录下执行如下流程
```
mkdir build
cd build
cmake ..
make
```
生成可执行文件 build/bin/test, ./test即可执行。
