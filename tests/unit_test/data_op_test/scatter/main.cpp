#define DOCTEST_CONFIG_IMPLEMENT
#include "doctest.h"
#include <vector>
#include <cstdint>
#include <random>   
#include <iostream> 

// 定义全局数据形状 
std::vector<std::vector<int64_t>> data_shape;

// 辅助函数：生成随机形状
void generate_random_data_shapes() {
    // 1. 初始化随机数生成器
    std::random_device rd;  
    std::mt19937 gen(rd()); 
    // 2. 定义随机范围
    // 随机生成 5 到 10 个测试用例
    std::uniform_int_distribution<> num_cases_dist(5, 10); 
    
    // 随机维度数量 (Rank): 1维 到 5维
    std::uniform_int_distribution<> rank_dist(1, 6); 
    
    // 随机每个维度的大小 (Dim Size): 1 到 32
   
    std::uniform_int_distribution<> size_dist(1, 32); 

    int num_cases = num_cases_dist(gen);
    
    printf("================ Random Shapes Generated ================\n");
    for (int i = 0; i < num_cases; ++i) {
        int rank = rank_dist(gen);
        std::vector<int64_t> shape;
        
        printf("Case %d: [", i);
        for (int r = 0; r < rank; ++r) {
            int64_t dim_size = size_dist(gen);
            shape.push_back(dim_size);
            printf("%ld%s", dim_size, (r == rank - 1) ? "" : ", ");
        }
        printf("]\n");
        
        data_shape.push_back(shape);
    }
    printf("=========================================================\n");
}

int main(int argc, char** argv) {
    // 1. 在运行测试前，先生成随机形状数据
    generate_random_data_shapes();

    // 2. 启动 doctest 测试框架
    doctest::Context context;
    context.applyCommandLine(argc, argv);
    int result = context.run(); // 运行所有 TEST_CASE (此时 data_shape 已有数据)
    
    if (context.shouldExit()) return result;
    return result;
}