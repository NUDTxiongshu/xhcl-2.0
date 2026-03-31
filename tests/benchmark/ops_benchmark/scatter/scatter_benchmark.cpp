#include "nanobench.h"
#include "thrust_common.hpp" 
#include "xhcl/tensor.hpp"
#include "cpu_common.hpp"    
#include <vector>
#include <string>
#include <random>
#include <iostream>
#include <iomanip>
#include <cmath>    
#include <algorithm>
#include <type_traits>
#include <cstdint>
#include <cstring>
#include <locale>
#include "doctest.h" 

extern int32_t warmup;
extern int32_t epochs;
//  验证工具 
template <typename T>
float to_float(T val) { return static_cast<float>(val); }

template <typename T>
void verify_results(const std::vector<T>& vec_xhcl, const std::vector<T>& vec_thrust, size_t size) {
    size_t error_count = 0;
    const size_t max_print_errors = 5;

    // 根据类型设定容差 
    float epsilon = 0.0f;
    if (std::is_same<T, sycl::half>::value) epsilon = 1e-3f;

    for (size_t i = 0; i < size; ++i) {
        float v1 = to_float(vec_xhcl[i]);
        float v2 = to_float(vec_thrust[i]);
        
        float diff = std::abs(v1 - v2);
        
        if (diff > epsilon) {
            if (error_count < max_print_errors) {
                std::cerr << " [ERROR] Index " << i 
                          << " XHCL=" << v1 
                          << " Thrust=" << v2 
                          << " Diff=" << diff << std::endl;
            }
            error_count++;
        }
    }

    if (error_count > 0) {
        throw std::runtime_error("Verification FAILED! Total errors: " + std::to_string(error_count));
    }
}
// 格式化工具 

// 自定义 locale 以支持千分位逗号 
struct comma_numpunct : std::numpunct<char> {
    char do_thousands_sep() const override { return ','; }
    std::string do_grouping() const override { return "\3"; }
};

//  全局配置 

// 定义测试的数据量列表
const std::vector<double> DATA_SIZES_MB = {
    0.10, 0.20, 0.39, 0.78, 1.56, 
    2.00, 4.00, 8.00, 10.00, 
    20.00, 30.00, 40.00, 50.00, 
    60.00, 70.00, 80.00, 90.00, 100.00
};

//  核心测试逻辑
template <typename T>
void run_benchmark_report(const std::string& type_name) {
    // 设置本地化格式 
    std::locale comma_locale(std::cout.getloc(), new comma_numpunct());
    std::cout.imbue(comma_locale);

    // 打印表头 
    std::cout << "\n====================================================================================================================================" << std::endl;
    std::cout << "                                                    NVIDIA COMPARISON REPORT (" << type_name << ")" << std::endl;
    std::cout << "====================================================================================================================================" << std::endl;
    
    // 双层表头
    //  Compare
    std::cout << std::setw(5) << " " << std::setw(15) << " " << std::setw(12) << " " 
              << " | " << std::setw(28) << std::string(11, ' ') + "XHCL" 
              << " | " << std::setw(28) << std::string(10, ' ') + "Thrust(CuDNN)" 
              << " | " << std::setw(15) << "Compare" << std::endl;
    
    // 右侧 XHCL/Cuda(%) 表头
    std::cout << std::setw(5)  << "No" 
              << std::setw(15) << "elem_num" 
              << std::setw(12) << "size(MB)" 
              << " | " << std::setw(14) << "time(ns)" << std::setw(14) << "perf(GB/s)"
              << " | " << std::setw(14) << "time(ns)" << std::setw(14) << "perf(GB/s)" 
              << " | " << std::setw(15) << "XHCL/Cuda(%)" << std::endl;
    
    std::cout << "------------------------------------------------------------------------------------------------------------------------------------" << std::endl;

    int row_idx = 1;

    for (double mb_size : DATA_SIZES_MB) {
        
        //  准备数据 
        int64_t total_bytes = static_cast<int64_t>(mb_size * 1024 * 1024);
        int64_t num_elements = total_bytes / sizeof(T);
        if (num_elements == 0) num_elements = 1;

        std::vector<int64_t> shape = {num_elements};

        // Host Resources
        std::vector<T> input_host(num_elements);
        std::vector<int> index_host(num_elements);
        std::vector<T> output_host_init(num_elements, static_cast<T>(0.0f));
        
        cpu_base::random_vector(input_host);
        std::iota(index_host.begin(), index_host.end(), 0);
        static std::random_device rd;
        static std::mt19937 gen(rd());
        std::shuffle(index_host.begin(), index_host.end(), gen);

        // XHCL Resources
        xhcl::handle handle;
        auto data_type = xhcl::type::FP32;
        if (std::is_same<T, half>::value) data_type = xhcl::type::FP16;
        else if (std::is_same<T, int>::value) data_type = xhcl::type::INT32;
        else if (std::is_same<T, xhcl::bfloat16>::value) data_type = xhcl::type::BF16;

        auto src_tensor = xhcl::tensor(handle, shape, data_type, xhcl::format_tag::DEFAULT);
        auto index_tensor = xhcl::tensor(handle, shape, xhcl::type::INT32, xhcl::format_tag::DEFAULT);
        auto dst_tensor = xhcl::tensor(handle, shape, data_type, xhcl::format_tag::DEFAULT);

        xhcl::memcpy_h2d(input_host.data(), src_tensor);
        xhcl::memcpy_h2d(index_host.data(), index_tensor);
        if constexpr (std::is_same_v<T, xhcl::bfloat16>) {
            xhcl::memcpy_h2d(output_host_init.data(), dst_tensor);
        } else {
            xhcl::fill(handle, dst_tensor, (void*)&output_host_init[0]);
        }
        handle.sync();

        // Thrust Resources
        using ThrustScalar = std::conditional_t<std::is_same_v<T, xhcl::bfloat16>, uint16_t, T>;
        cuda_base::ThrustContext<ThrustScalar>* thrust_ctx = nullptr;

        if constexpr (std::is_same_v<T, xhcl::bfloat16>) {
            static_assert(sizeof(T) == sizeof(uint16_t), "BF16 should be 16 bits");
            std::vector<ThrustScalar> input_u16(num_elements);
            std::vector<ThrustScalar> output_u16(num_elements);
            std::memcpy(input_u16.data(), input_host.data(), num_elements * sizeof(ThrustScalar));
            std::memcpy(output_u16.data(), output_host_init.data(), num_elements * sizeof(ThrustScalar));
            thrust_ctx = cuda_base::scatter_prepare<ThrustScalar>(input_u16, index_host, output_u16);
        } else {
            thrust_ctx = cuda_base::scatter_prepare<ThrustScalar>(input_host, index_host, output_host_init);
        }
    
        cuda_base::device_sync();

        //  运行测试 
        ankerl::nanobench::Bench b;
        b.output(nullptr); // 禁止 Nanobench 默认打印
        b.warmup(warmup).epochs(epochs).epochIterations(1).relative(true);

        // 1. Run Thrust
        b.run("Thrust", [&]() {
            cuda_base::scatter_run<ThrustScalar>(thrust_ctx);
            cuda_base::device_sync();
        });

        // 2. Run XHCL
        b.run("XHCL", [&]() {
            xhcl::scatter(handle, src_tensor, index_tensor, dst_tensor);
            handle.sync();
        });
        std::vector<T> res_xhcl(num_elements);
        std::vector<T> res_thrust(num_elements);

        // 取回数据
        xhcl::memcpy_d2h(dst_tensor, res_xhcl.data());
        if constexpr (std::is_same_v<T, xhcl::bfloat16>) {
            std::vector<ThrustScalar> res_thrust_u16(num_elements);
            cuda_base::scatter_get_result<ThrustScalar>(thrust_ctx, res_thrust_u16);
            for (int64_t i = 0; i < num_elements; ++i) {
                res_thrust[i].value = res_thrust_u16[i];
            }
        } else {
            cuda_base::scatter_get_result<ThrustScalar>(thrust_ctx, res_thrust);
        }

        // 执行验证
        try {
            verify_results(res_xhcl, res_thrust, num_elements);
        } catch (const std::exception& e) {
            std::cout << "\n\n[FATAL] Verification Failed at Size " << mb_size << "MB" << std::endl;
            std::cerr << e.what() << std::endl;
            cuda_base::scatter_teardown<ThrustScalar>(thrust_ctx);
            throw; 
        }
        // 获取结果与计算
        auto results = b.results();
        
        
        double time_thrust_sec = results[0].median(ankerl::nanobench::Result::Measure::elapsed);
        double time_xhcl_sec   = results[1].median(ankerl::nanobench::Result::Measure::elapsed);

        // 转换为纳秒
        double time_thrust_ns = time_thrust_sec * 1e9;
        double time_xhcl_ns   = time_xhcl_sec * 1e9;

      
        double bytes = static_cast<double>(total_bytes);
        double gb_per_sec_thrust = (bytes / 1e9) / time_thrust_sec;
        double gb_per_sec_xhcl   = (bytes / 1e9) / time_xhcl_sec;

        // 修改点 3: 计算百分比 (XHCL time / Thrust time)
        double ratio_percent = ( time_thrust_ns/time_xhcl_ns) * 100.0;

        // 格式化输出行 
        std::cout << std::setw(5)  << row_idx 
                  << std::setw(15) << num_elements 
                  << std::setw(12) << std::fixed << std::setprecision(2) << mb_size 
                  << " | " 
                  // XHCL Result
                  << std::setw(14) << std::fixed << std::setprecision(2) << time_xhcl_ns
                  << std::setw(14) << std::fixed << std::setprecision(2) << gb_per_sec_xhcl
                  << " | " 
                  // Thrust Result
                  << std::setw(14) << std::fixed << std::setprecision(2) << time_thrust_ns
                  << std::setw(14) << std::fixed << std::setprecision(2) << gb_per_sec_thrust
                  << " | "
                  // 修改点 4: 输出百分比
                  << std::setw(14) << std::fixed << std::setprecision(2) << ratio_percent << "%"
                  << std::endl;

        // 清理
        cuda_base::scatter_teardown<ThrustScalar>(thrust_ctx);
        row_idx++;
    }
    std::cout << "====================================================================================================================================\n" << std::endl;
}
//  注册测试用例
TEST_CASE("report scatter FP32") { run_benchmark_report<float>("FP32"); }
TEST_CASE("report scatter FP16") { run_benchmark_report<half>("FP16"); }
TEST_CASE("report scatter INT32") { run_benchmark_report<int>("INT32"); }
TEST_CASE("report scatter BF16")  {run_benchmark_report<xhcl::bfloat16>("BF16"); }