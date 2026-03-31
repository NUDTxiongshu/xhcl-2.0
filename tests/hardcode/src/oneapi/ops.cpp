#include "oneapi_base.hpp"

namespace oneapi_base {
// template void gemm_test(std::vector<float> &input, std::vector<float> &output,
//                         std::vector<float> &weight, int M, int N, int K);

// template <typename T>
// void gemm_test(std::vector<T> &input, std::vector<T> &output,
//                std::vector<T> &weight, int M, int N, int K) {
//   sycl::queue q(sycl::gpu_selector{});
//   std::cout << "Using device: " << q.get_device().get_info<sycl::info::device::name>() << std::endl;

//   // 2. 创建 oneDNN 引擎和流 (使用 SYCL 互操作)
//   dnnl::engine eng = dnnl::sycl_interop::make_engine(q.get_device(), q.get_context());
//   dnnl::stream strm = dnnl::sycl_interop::make_stream(eng, q);
  
//   auto oneapi_dtype = dnnl::memory::data_type::f32;

//   sycl::buffer<float, 1> l_buffer(input.data(), sycl::range<1>(M * K));
//   sycl::buffer<float, 1> r_buffer(weight.data(), sycl::range<1>(K * N));
//   sycl::buffer<float, 1> o_buffer(output.data(), sycl::range<1>(M * N));
  
//   dnnl::memory::desc l_md({static_cast<int>(M), static_cast<long>(K)},
//                           oneapi_dtype, dnnl::memory::format_tag::ab);
//   dnnl::memory::desc r_md({static_cast<int>(K), static_cast<long>(N)},
//                           oneapi_dtype, dnnl::memory::format_tag::ab);
//   dnnl::memory::desc o_md({static_cast<int>(M), static_cast<long>(N)},
//                           oneapi_dtype, dnnl::memory::format_tag::ab);

//   dnnl::memory l_mem = dnnl::sycl_interop::make_memory(l_md, eng, l_buffer);
//   dnnl::memory r_mem = dnnl::sycl_interop::make_memory(r_md, eng, r_buffer);
//   dnnl::memory o_mem = dnnl::sycl_interop::make_memory(o_md, eng, o_buffer);

//   dnnl::matmul::primitive_desc matmul_pd(eng, l_md, r_md, o_md);
//   dnnl::matmul matmul_prim(matmul_pd);

//   matmul_prim.execute(strm,
//                       {{DNNL_ARG_SRC, l_mem},
//                       {DNNL_ARG_WEIGHTS, r_mem},
//                       {DNNL_ARG_DST, o_mem}});
//   strm.wait();
// }

void rmsnorm_oneapi(const float *d_input, const float *d_gamma, float *d_output,
                float epsilon, int n, int c) {
    sycl::queue q(sycl::gpu_selector{});

    sycl::buffer<float> buf_input(d_input, sycl::range<1>(n*c));
    sycl::buffer<float> buf_gamma(d_gamma, sycl::range<1>(c));
    sycl::buffer<float> buf_output(d_output, sycl::range<1>(n*c));
    
    std::vector<float> zero_init(n, 0.0f);
    sycl::buffer<float,1> buf_sum(zero_init.data(), sycl::range<1>(n));

    size_t local = 256;
    size_t global = ((c + local - 1) / local) * local;

    q.submit([&](sycl::handler &h){
        auto in = buf_input.template get_access<sycl::access::mode::read>(h);
        auto sum_acc = buf_sum.template get_access<sycl::access::mode::write>(h);
        sycl::local_accessor<float, 1> local_mem(sycl::range<1>(local), h);

        h.parallel_for<class user_reduce>(sycl::nd_range<2>(sycl::range<2>(global, n), sycl::range<2>(local, 1)),
            [=](sycl::nd_item<2> item){
                size_t gid = item.get_global_id(0);
                size_t lid = item.get_local_id(0);
                size_t ibatch = item.get_global_id(1);
                float val = 0.0f;
                if (gid < c) {
                    float v = in[ibatch * c + gid];
                    val = v * v;
                }
                local_mem[lid] = val;
                item.barrier(sycl::access::fence_space::local_space);

                for (size_t stride = item.get_local_range(0)/2; stride > 0; stride >>= 1) {
                    if (lid < stride) local_mem[lid] += local_mem[lid + stride];
                    item.barrier(sycl::access::fence_space::local_space);
                }

                if (lid == 0) {
                    sycl::atomic_ref<float, sycl::memory_order::relaxed,
                                    sycl::memory_scope::device,
                                    sycl::access::address_space::global_space>
                        aref(sum_acc[ibatch]);
                    aref.fetch_add(local_mem[0]);
                }
            });
    });
    
    // normalization kernel
    q.submit([&](sycl::handler &h){
        auto in = buf_input.template get_access<sycl::access::mode::read>(h);
        auto out = buf_output.template get_access<sycl::access::mode::write>(h);
        auto g = buf_gamma.template get_access<sycl::access::mode::read>(h);
        auto sum_acc = buf_sum.template get_access<sycl::access::mode::read>(h);
        h.parallel_for<class user_norm>(sycl::range<2>(n,c), [=](sycl::id<2> idx){
            size_t i = idx[0];
            size_t j = idx[1];
            
            out[i*c+j] = (in[i*c+j] / ::sycl::sqrt(sum_acc[i] / c + epsilon)) * g[j];
        });
    });

    q.wait();
}

}  // namespace oneapi_base

