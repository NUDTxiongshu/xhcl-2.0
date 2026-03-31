#ifndef __SYCL_SWIGLU_FP16_IMPL_CPP__
#define __SYCL_SWIGLU_FP16_IMPL_CPP__

#include "sycl_swiglu_impl.hpp"

namespace xhcl {
namespace ops {
namespace swiglu_base {

void swiglu_fp16(xhcl::handle &handle, ::sycl::buffer<::sycl::half> *input,
                    ::sycl::buffer<::sycl::half> *weight, ::sycl::buffer<::sycl::half> *bias,
                    ::sycl::buffer<::sycl::half> *output, float beta, int M, int N, int K) {
  
  auto sycl_queue =
      static_cast<::sycl::queue *>((handle.getStream().getSyclQueue())[0]);
  sycl_queue->submit([&](::sycl::handler &cgh) {
    auto input_data =
        input->template get_access<::sycl::access::mode::read_write>(
            cgh);
    auto weight_data =
        weight->template get_access<::sycl::access::mode::read_write>(
            cgh);
    auto bias_data =
        bias->template get_access<::sycl::access::mode::read_write>(
            cgh);
    auto output_data =
        output->template get_access<::sycl::access::mode::read_write>(
            cgh);

    cgh.parallel_for<class swiglu_fp16>(sycl::range<2>(M, N), [=](sycl::id<2> idx) {
        int i = idx[0], j = idx[1];
        float gate = 0, up = 0;
        for (int k = 0; k < K; ++k) {
            gate += static_cast<float>(input_data[i * K + k]) * static_cast<float>(weight_data[k * (2*N) + j]);
            up   += static_cast<float>(input_data[i * K + k]) * static_cast<float>(weight_data[k * (2*N) + N + j]);
        }
        gate += static_cast<float>(bias_data[j]);
        up += static_cast<float>(bias_data[N + j]);
        float silu = gate / (1.0f + ::sycl::exp(-gate));
        output_data[i * N + j] = static_cast<::sycl::half>(silu * up);
    });
  });
}

}  // namespace swiglu_base
}  // namespace ops
}  // namespace xhcl

#endif  // __SYCL_SWIGLU_FP16_IMPL_CPP__