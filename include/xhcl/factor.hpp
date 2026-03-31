#ifndef __FACTOR_HPP__
#define __FACTOR_HPP__

#include "xhcl/base.hpp"
#include "xhcl/common.hpp"

namespace xhcl {

template <typename T>
class factor {
 public:
  using creator = std::function<std::unique_ptr<T>()>;//using creator是给等号右边的类型起个名字叫做creator,std::function<>是一个通用的函数包装器，例如function<int(float)>表示一个接受float参数并返回int的函数类型，std::unique_ptr<T>()这里表示一个不接受参数但返回std::unique_ptr<T>的函数类型,翻译过来就是我不接受任何输入参数，但我会创建一个新的T类型的对象，把他装到智能指针里交给你
  using creator_res = std::optional<std::unique_ptr<T>>;
  static creator_res create(const std::string &type) {//查一个静态Map(注册表，例如我们在sycl_register.hpp中注册的各种实现类，那个就是把要注册的写入到这个map里面)，根据type字符串找到对应的创建函数，然后调用它来创建一个实例
    auto item = regist_list.find(type);
    if (item == regist_list.end()) {
      throw std::runtime_error("Op not registered: " + type);
    }
    return std::make_optional<std::unique_ptr<T>>(item->second());
  }

  static void regist(const std::string &name, creator &&cret) {
    auto item = regist_list.find(name);
    // only regist once
    if (item == regist_list.end()) {
      regist_list[name] = std::move(cret);
    }
  }

 private:
  static std::unordered_map<std::string, creator> regist_list;
};

template <typename T>
std::unordered_map<std::string, typename factor<T>::creator>
    factor<T>::regist_list;

#define FACT_EASY_REGIST(BASECLASS, DERIVECLASS, CREATOR) \
  factor<BASECLASS>::regist(DERIVECLASS, CREATOR)

#define FACT_EASY_CREATOR(BASECLASS, DERIVECLASS) \
  factor<BASECLASS>::create(DERIVECLASS)

/*========================op abstract===================== */
class base_factor {
 public:
  virtual ~base_factor() {}
};

namespace ops {
struct softmax_params {
  int group_limit = 1;
  int group_size = 1;
  int adims[3] = {0};
  int thread_size = 1;
  int row_loop_times = 1;
  int group_loop_times = 1;
  int group_num = 1;
  int col_dims_pad = 1;
  int row_num = 1;
  void **tmp_device = nullptr;
};

class activation_factor : public base_factor {
 public:
  virtual void impl(xhcl::handle &handle, xhcl::op_t runway,
                    xhcl::tensor &src_tensor, xhcl::tensor &dst_tensor,
                    void *alpha, void *beta) = 0;
};

class scal_factor : public base_factor {
 public:
  virtual void impl(xhcl::handle &handle, int n, void *alpha, xhcl::tensor &x,
                    int incx) = 0;
};

class axpy_factor : public base_factor {
 public:
  virtual void impl(xhcl::handle &handle, int n, void *alpha, xhcl::tensor &x,
                    int incx, xhcl::tensor &y, int incy) = 0;
};

class dropout_factor : public base_factor {
 public:
  virtual void impl(xhcl::handle &handle, xhcl::tensor &input,
                    xhcl::tensor &output, xhcl::tensor &tag, float p,
                    void *op_params) = 0;
};

class clamp_factor : public base_factor {
 public:
  virtual void impl(xhcl::handle &handle, xhcl::tensor &input,
                    xhcl::tensor &output, void *lower_limit,
                    void *upper_limit) = 0;
};

class softmax_factor : public base_factor {
 public:
  virtual void impl(xhcl::handle &handle, xhcl::SoftmaxMode_t mode,
                    xhcl::tensor &input, xhcl::tensor &output, void *op_params,
                    void *alpha, void *beta) = 0;
};

class elementwise_factor : public base_factor {
 public:
  virtual void impl(xhcl::handle &handle, xhcl::tensor &input0_tensor,
                    xhcl::tensor &input1_tensor, xhcl::tensor &output_tensor,
                    void *op_params, void *alpha0, void *alpha1,
                    void *beta) = 0;
};

class normalization_factor : public base_factor {
 public:
  virtual void impl(xhcl::handle &handle, xhcl::tensor &input,
                    xhcl::tensor &output, xhcl::tensor &gamma,
                    xhcl::tensor &beta, xhcl::tensor &running_mean,
                    xhcl::tensor &running_var, void *tmp_device,
                    float epsilon) = 0;
};

class reduce_factor : public base_factor {
 public:
  virtual void impl(xhcl::handle &handle, xhcl::tensor &input_tensor,
                    xhcl::tensor &output_tensor, void *op_paramsn) = 0;
};

class matmul_factor : public base_factor {
 public:
  virtual void impl(xhcl::handle &handle, xhcl::tensor &tensor_l,
                    xhcl::tensor &tensor_r, xhcl::tensor &tensor_out,
                    void *alpha0, void *alpha1, void *beta) = 0;
};

class iamax_factor : public base_factor {
 public:
  virtual void impl(xhcl::handle &handle, xhcl::tensor &input_tensor,
                    xhcl::tensor &output_tensor, void *_temp_mem_device) = 0;
};

class linear_factor : public base_factor {
 public:
  virtual void impl(xhcl::handle &handle, xhcl::tensor &input,
                    xhcl::tensor &output, xhcl::tensor &weight,
                    xhcl::tensor &bias, bool aten_linear_option) = 0;
};

class fusion_factor : public base_factor {
 public:
  virtual void impl(xhcl::handle &handle, xhcl::tensor &input0,
                    xhcl::tensor &input1, xhcl::tensor &input2,
                    xhcl::tensor &output, void *alpha, void *beta) = 0;
};

class gemm_factor : public base_factor {
 public:
  virtual void impl(xhcl::handle &handle, xhcl::tensor &tensor_l,
                    xhcl::tensor &tensor_r, xhcl::tensor &tensor_out,
                    void *alpha, void *beta) = 0;
};

class gemv_factor : public base_factor {
 public:
  virtual void impl(xhcl::handle &handle, xhcl::tensor &x_tensor,
                    xhcl::tensor &A_tensor, xhcl::tensor &y_tensor) = 0;
};

class remainder_factor : public base_factor {
 public:
  virtual void impl(xhcl::handle &handle, xhcl::tensor &input0,
                    xhcl::tensor &input1, xhcl::tensor &output) = 0;
};

class rsub_factor : public base_factor {
 public:
  virtual void impl(xhcl::handle &handle, xhcl::tensor &input0,
                    xhcl::tensor &input1, xhcl::tensor &output,
                    void *alpha = nullptr) = 0;
};

class mean_factor : public base_factor {
 public:
  virtual void impl(xhcl::handle &handle, xhcl::tensor &input,
                    xhcl::tensor &output, int dimension = 0,
                    void *op_params = nullptr) = 0;
};

class arange_factor : public base_factor {
 public:
  virtual void impl(xhcl::handle &handle, xhcl::tensor &output, void *start,
                    void *end, void *step) = 0;
};

class histgram_factor : public base_factor {
 public:
  virtual void impl(xhcl::handle &handle, xhcl::tensor &input,
                    xhcl::tensor &output, int num_levels, float lower_level,
                    float upper_level) = 0;
};

class swiglu_factor : public base_factor {
 public:
  virtual void impl(xhcl::handle &handle, xhcl::tensor &input, xhcl::tensor &weight,
                    xhcl::tensor &bias, xhcl::tensor &output, float beta) = 0;
};

}  // namespace ops
namespace cnn {
struct conv_params {
  int n = 1;        // Batch Size (批大小，一次训练或推理所选取的样本数)
  int c_in = 1;     // Input Channels (输入通道数，输入张量的深度维度，通常对应于颜色通道数，举例子就是RGB图像的3个通道红绿蓝)
  int c_out = 1;    // Output Channels (输出通道数，你使用了多少个不同的卷积核，每个卷积核会生成一个输出通道)
  int k_c = 1;      // Kernel Channels (卷积核通道数，通常等于输入通道数。卷积是对输入的所有通道进行加权求和。如果输入有 3 层厚，卷积核必须也是 3 层厚，才能把这 3 层的数据同时卷进去，最后压缩成 1 个数值)
  int k_h = 1;      // Kernel Height (卷积核高度，例如3*11卷积核的高度是3)
  int k_w = 1;      // Kernel Width (卷积核宽度，例如3*11卷积核的宽度是11)
  int in_h = 1;     // Input Height (输入高度，特征图的高度)
  int in_w = 1;     // Input Width (输入宽度，特征图的宽度)
  int out_h = 1;    // Output Height (输出高度)
  int out_w = 1;    // Output Width (输出宽度)
  int h_pad = 0;    // Height Padding (高度填充)
  int w_pad = 0;    // Width Padding (宽度填充)
  int h_stride = 1; // Height Stride (高度步长)
  int w_stride = 1; // Width Stride (宽度步长)
  void *tmp_device_mem = nullptr; // Temporary Device Memory (临时设备内存指针)
};

class avgpool2d_factor : public base_factor {
 public:
  virtual void impl(xhcl::handle &handle, xhcl::tensor &input,
                    xhcl::tensor &output, xhcl::dims &kernel_size,
                    xhcl::dims &stride, xhcl::dims paddding = {0, 0, 0, 0}) = 0;
};

class maxpool2d_factor : public base_factor {
 public:
  virtual void impl(xhcl::handle &handle, xhcl::tensor &input,
                    xhcl::tensor &output, xhcl::dims &kernel_size,
                    xhcl::dims &stride, xhcl::dims dilation, xhcl::dims paddding = {0, 0, 0, 0}) = 0;
};

class convolution_factor : public base_factor {
 public:
  virtual void impl(xhcl::handle &handle, xhcl::tensor &input,
                    xhcl::tensor &filter, xhcl::tensor &output,
                    xhcl::cnn::conv_params &params, void *alpha = nullptr,
                    void *beta = nullptr) = 0;
};

class convolution_backward_data_factor : public base_factor {
 public:
  /**
   * @brief 卷积反向传播（数据梯度）接口
   * 计算损失函数相对于输入数据的梯度。
   * 此操作通常被称为转置卷积或反卷积。
   * 
   * @param handle xhcl 上下文句柄（管理流/队列）。
   * @param grad_output 损失函数相对于输出张量的梯度 (dy)。
   * @param filter 前向传播中使用的滤波器（权重）张量。
   * @param grad_input 输出：损失函数相对于输入张量的梯度 (dx)。
   * @param params 卷积参数（步长、填充、膨胀等）。
   * @param alpha 结果的缩放因子。
   * @param beta grad_input 中现有值的缩放因子。
   */
  virtual void impl(xhcl::handle &handle, xhcl::tensor &grad_output,
                    xhcl::tensor &filter, xhcl::tensor &grad_input,
                    xhcl::cnn::conv_params &params, void *alpha = nullptr,
                    void *beta = nullptr) = 0;
};

}  // namespace cnn

}  // namespace xhcl

#endif  // __FACTOR_HPP__
