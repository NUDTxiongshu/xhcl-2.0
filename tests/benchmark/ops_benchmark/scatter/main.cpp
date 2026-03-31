#define ANKERL_NANOBENCH_IMPLEMENT
#include "nanobench.h"
#define DOCTEST_CONFIG_IMPLEMENT
#include "doctest.h"

#include "xhcl/xhcl.hpp" 
#include <vector>
#include <cstdint>
#include <iostream>


int32_t warmup = 500;
int32_t epochs = 500;


int main(int argc, char** argv) {
    doctest::Context context;

    // ================== 配置 Doctest ==================
   
    context.setOption("abort-after", 5);      // 失败 5 次后停止测试
    context.setOption("order-by", "name");    // 按测试用例名称排序
    context.applyCommandLine(argc, argv);
    context.setOption("no-breaks", true);     // 断言失败时不中断调试器
    // ================== 打印当前配置 ==================
    std::cout << "benchmark params :" << std::endl;
    std::cout << "--------- warmup : " << warmup << std::endl;
    std::cout << "--------- epochs : " << epochs << std::endl;

    // ================== 运行测试 ==================
    int res = context.run(); 
    if (context.shouldExit()) 
        return res;

    return res;
}