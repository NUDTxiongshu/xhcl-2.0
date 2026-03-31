#ifndef _XHCL_TYPES_
#define _XHCL_TYPES_
#include "CL/sycl.hpp"
#include "xhcl/base.hpp"

namespace xhcl
{

#define default_alignment 128
#define cpu_alignment 128
#define nvidia_alignment 128

  typedef int64_t dim_t;
  typedef dim_t dim;
  typedef std::vector<dim> dims;

  typedef int stream_id;

  enum type
  {
    DOUBLE = 4 + (0 << 3),
    INT64 = 4 + (2 << 3),
    UINT64 = 4 + (3 << 3),

    FP32 = 3 + (0 << 3),
    INT32 = 3 + (2 << 3),
    UINT32 = 3 + (3 << 3),

    FP16 = 2 + (0 << 3),
    BF16 = 2 + (1 << 3),
    INT16 = 2 + (2 << 3),
    UINT16 = 2 + (3 << 3),

    BOOL = 1 + (2 << 3),
    INT8 = 1 + (3 << 3),
    UINT8 = BOOL
  };

  constexpr int size_of_data_type(type t) { return 1 << ((t & 0x7) - 1); }

  class bfloat16
  {
  public:
    uint16_t value;
    bfloat16() : value(0) {}

    explicit bfloat16(float f)
    {
      // 使用联合体直接获取float的二进制表示
      union
      {
        float f_val;
        uint32_t u32_val;
      } tmp;
      tmp.f_val = f;

      // 截取高16位作为bfloat16的值
      value = static_cast<uint16_t>(tmp.u32_val >> 16);
    }

    // bfloat16(uint16_t n) : value(n) {}
    // 委托构造
    bfloat16(double d) : bfloat16(static_cast<float>(d)) {}
    bfloat16(int i) : bfloat16(static_cast<float>(i)) {}

    operator float() const
    {
      union
      {
        float f_val;
        uint32_t u32_val;
      } tmp;
      tmp.u32_val = static_cast<uint32_t>(value) << 16; // 左移16位补0
      return tmp.f_val;
    }

    // 赋值float的运算符重载
    bfloat16 &operator=(float f)
    {
      bfloat16 tmp_value(f);
      this->value = tmp_value.value;
      return *this;
    }

    bfloat16 &operator=(const bfloat16 &rhs)
    {
      if (this != &rhs)
      {
        value = rhs.value; // 直接拷贝16位值[8](@ref)
      }
      return *this;
    }

    friend std::ostream &operator<<(std::ostream &os, const bfloat16 &bf16)
    {
      return os << static_cast<float>(bf16);
    }
  };

  typedef enum
  {
    // The operation was successful
    xhcl_success = 0,
    // The operation failed due to an out-of-memory condition
    xhcl_out_of_memory = 1,
    // The operation fialed because of incorrect functions arguments
    xhcl_invalid_arguments = 2,
    // The operation failed because requested functionality is not implemented
    xhcl_unimplemented = 3,
    // The last available implementation is reached
    xhcl_last_impl_reached = 4,
    // Hanlde or Ops failed on run
    xhcl_runtime_error = 5,
    // Queried element is not required for given Ops
    pefdnn_not_required = 6,
    // The shape cannot be inferref or compiled
    xhcl_invalid_shape = 7,
    // The data type cannot be inferred or compiled
    xhcl_invalid_data_type = 8,
  } xhcl_status_t;

  enum class format_tag : uint16_t
  {
    NCHW,
    NHWC,
    CHW,
    DEFAULT
  };

  // use for unit test
  enum class trans_direct : char
  {
    D2H = 0,
    H2D = 1,
    D2D = 2
  };

  enum class data_loc : char
  {
    inplace = 0,
    outplace = 1
  };
  enum class runway : uint16_t
  {
    forward,
    backward
  };

  enum class op_t : uint16_t
  {
    // Activation
    relu = 0x0001,
    silu,
    sigmoid,
    gelu,
    tanh,
    swiglu,

    // ElementWise
    mul = 0x000f,
    add,
    sub,
    div,
    pow,
    neg,
    eq,
    gt,
    lt,
    ge,
    divide_,
    reciprocal,
    max,
    min,
    maximum,
    minimum,
    atan,
    bitwise_and,
    bitwise_or,
    bitwise_not,
    bitwise_xor,
    bitwise_shift_left,
    bitwise_shift_right,
    exp,
    log,
    sqrt,
    cos,
    sin,

    // Mean
    single_dim_row = 0x00ff,
    single_dim_col,
    all_dims_row,
    all_dims_col,
    reduce_add,
    reduce_argmax,
    reduce_and,

    // Other
    histgram,

    // Normalization
    batch_norm = 0x0ff0,
    layer_norm,
    rms_norm,
    batch_norm_inference,
    layer_norm_inference,

    // Softmax
    softmax_fast = 0xf000,
    softmax_accurate,
    softmax_log,

    // CNN
    gemm_align = 0xf00f,
    direct_conv,
    implicit_gemm,
    im2col_gemm,
    wingrand,
    avg_pool2d,
    max_pool2d_origin,
    max_pool2d_indices,
   
    // fusion
    addcmul = 0xfff0,
    addcdiv,
    addmm,
    bmm,

    // default
    forward,
    backward,
    unimpl_op = 0xffff
  };

  enum class activation_t : uint16_t
  {
    relu = 0x0001,
    silu,
    sigmoid,
    gelu,
    tanh,
  };

  enum class elementwise_t : uint16_t
  {
    mul = 0x000f,
    add,
    sub,
    div,
    pow,
    neg,
    eq,
    gt,
    lt,
    ge,
    divide_,
    reciprocal,
    max,
    min,
    maximum,
    minimum,
    atan,
    bitwise_and,
    bitwise_or,
    bitwise_not,
    bitwise_xor,
    bitwise_shift_left,
    bitwise_shift_right,
    exp,
    log,
    sqrt,
    cos,
    sin
  };

  enum class op_mean_t : uint16_t
  {
    single_dim_row = 0x00ff,
    single_dim_col,
    all_dims_row,
    all_dims_col
  };

  enum class normalization_t : uint16_t
  {
    batch_norm = 0x0ff0,
    layer_norm
  };

  enum class SoftmaxAlgorithm_t : uint16_t
  {
    softmax_fast = 0xf000,
    softmax_accurate,
    softmax_log
  };

  enum class SoftmaxMode_t : uint16_t
  {
    instance,
    channel
  };

  enum class algo_t : uint16_t
  {
    relu_test,
    gelu_test,
    silu_test,
    sigmoid_test,
    tanh_test,
  };

} // namespace xhcl

#endif // _XHCL_TYPES_
