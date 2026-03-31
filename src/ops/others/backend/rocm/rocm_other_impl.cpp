#ifndef __ROCM_OTHERS_IMPL_CPP__
#define __ROCM_OTHERS_IMPL_CPP__

#include "rocm_others_impl.hpp"

namespace xhcl
{
    namespace ops
    {

        // -------------------rocm_others_tensor--------------------------
        void dropout_rocm::impl(xhcl::handle &handle, xhcl::tensor &input,
                                xhcl::tensor &output, xhcl::tensor &tag, float p,
                                void *op_params)
        {
            DEBUG("miopen dropout forward impl enter!\n");

            RocmParams *dropout_op_params = static_cast<struct RocmParams *>(op_params);
            
            void *d_input = (static_cast<tensor_data *>(input.ts_data)
                                 ->getTensorPtr(handle, ROCM_BACKEND));
            void *d_output = (static_cast<tensor_data *>(output.ts_data)
                                  ->getTensorPtr(handle, ROCM_BACKEND));
            auto dropout_desc =
            static_cast<miopenDropoutDescriptor_t *>(dropout_op_params->op_desc);
            miopenDropoutForward(*(dropout_op_params->miopen_handle), *dropout_desc,
                      *(dropout_op_params->input0_desc),
                      *(dropout_op_params->input0_desc), d_input,
                      *(dropout_op_params->output_desc), d_output,
                      dropout_op_params->workspace0,
                      dropout_op_params->workspace0_size);
        }

    } // namespace ops
} // namespace xhcl

#endif // __ROCM_OTHERS_IMPL_HPP__
