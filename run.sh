#!/usr/bin/env bash
set -euo pipefail

#export MKLROOT=/opt/intel/oneapi/mkl/2024.2

#export TBBROOT=/opt/intel/oneapi/tbb/2021.13
export KERNEL_SIZE=7 # 3 5 7 9 跟PYthon脚本对应,用来测试yolov8跟sycl性能对比
export CPATH=$CPATH:/opt/intel/oneapi/compiler/2024.2/include/:/opt/intel/oneapi/compiler/2024.2/include/sycl
export PATH="/opt/intel/oneapi/compiler/2024.2/bin:$PATH"

export LD_LIBRARY_PATH=/opt/intel/oneapi/compiler/2024.2/lib:$LD_LIBRARY_PATH:$TBBROOT/lib/intel64/gcc4.8

cd /data2/fangjianbin/xs/xhcl-2.0/build || exit 1

#rm -f CMakeCache.txt
#rm -rf *

# 加上 -DTBB_DIR 指定 TBB 配置文件位置
cmake ..

# 仅构建反向卷积 NCHW benchmark 及其直接依赖，避免全量链接耗时
cmake --build . --target xhcl conv_backward_data_nchw_benchmark_fp32 -j16
#python3 ../tools/benchmarks/conv_bwd_compare.py
cp lib/libxhcl.so /usr/local/lib/
./bin/benchmark/cnn/conv_backward_data_nchw_benchmark_fp32
