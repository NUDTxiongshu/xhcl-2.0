#ifndef __XHCL_TENSOR__
#define __XHCL_TENSOR__

#include "xhcl/debug.hpp"
#include "xhcl/export.hpp"
#include "xhcl/handle.hpp"

namespace xhcl {

struct tensor {
 private:
  struct tensor_desc_t {
    xhcl::dims dims;
    xhcl::type type;
    xhcl::format_tag ftag;
    size_t size;
  };
  std::atomic_int *_ref_cnt;

 public:
  xhcl::handle &handle;
  struct tensor_desc_t *t_desc = nullptr;
  void *ts_data = nullptr;
  /* USM demo*/
  // void *t_data = nullptr;
  // void *host_t_data = nullptr;

  tensor(xhcl::handle &handle, xhcl::dims t_dims, xhcl::type t_type,
         xhcl::format_tag t_ftag);

  tensor(xhcl::handle &handle, void *t_data, xhcl::dims t_dims,
         xhcl::type t_type, xhcl::format_tag t_ftag);

  tensor(const tensor &other) : handle(other.handle) {
    DEBUG("tensor 拷贝构造!\n");
    // this->t_data = other.t_data;
    this->t_desc = other.t_desc;
    this->ts_data = other.ts_data;
    this->_ref_cnt = other._ref_cnt;
    (*_ref_cnt)++;
  }

  // TODO(wangpei): later to do.
  // tensor(tensor &&other) : handle(other.handle) {
  //   DEBUG("tensor 移动拷贝构造!\n");
  //   this->t_desc = other.t_desc;
  //   this->ts_data = other.ts_data;
  //   this->_ref_cnt = other._ref_cnt;
  //   other.t_desc = nullptr;
  //   other.ts_data = nullptr;
  //   other._ref_cnt = nullptr;
  // }

  tensor &operator=(const tensor &other) {
    DEBUG("tensor 赋值构造!\n");
    // this->t_data = other.t_data;
    this->handle = other.handle;
    this->t_desc = other.t_desc;
    this->ts_data = other.ts_data;
    this->_ref_cnt = other._ref_cnt;
    (*_ref_cnt)++;
    return *this;
  }

  xhcl::tensor::tensor_desc_t getTensorDesc() {
    return *static_cast<tensor_desc_t *>(t_desc);
  }

  void setTensorDesc(xhcl::dims t_dims, xhcl::type t_type,
                     xhcl::format_tag t_ftag) {
    auto tensor_desc = static_cast<tensor_desc_t *>(t_desc);
    tensor_desc->dims = t_dims;
    tensor_desc->ftag = t_ftag;
    tensor_desc->type = t_type;
  }

  xhcl::dims getTensorDims() {
    auto tensor_desc = static_cast<tensor_desc_t *>(t_desc);
    return tensor_desc->dims;
  }

  void setTensorDims(xhcl::dims t_dims) {
    auto tensor_desc = static_cast<tensor_desc_t *>(t_desc);
    size_t data_size = 1;
    for (int i = 0; i < t_dims.size(); i++) {
      data_size *= t_dims[i];
    }
    tensor_desc->dims = t_dims;
    tensor_desc->size = data_size;
  }

  size_t getTensorSize() {
    auto tensor_desc = static_cast<tensor_desc_t *>(t_desc);
    return tensor_desc->size;
  }

  xhcl::format_tag getTensorFormat() {
    auto tensor_desc = static_cast<tensor_desc_t *>(t_desc);
    return tensor_desc->ftag;
  }

  void setTensorFormat(xhcl::format_tag t_ftag) {
    auto tensor_desc = static_cast<tensor_desc_t *>(t_desc);
    tensor_desc->ftag = t_ftag;
  }

  xhcl::type getTensorType() {
    auto tensor_desc = static_cast<tensor_desc_t *>(t_desc);
    return tensor_desc->type;
  }

  void setTensorType(xhcl::type type) {
    auto tensor_desc = static_cast<tensor_desc_t *>(t_desc);
    tensor_desc->type = type;
  }

  ~tensor();
};

XHCL_EXPORT void memcpy_d2h(xhcl::tensor &device_tensor, void *host_ptr,
                            size_t size = 0, size_t offset = 0);

XHCL_EXPORT void memcpy_h2d(void *host_ptr, xhcl::tensor &device_tensor,
                            size_t size = 0, size_t offset = 0);

XHCL_EXPORT void memcpy_d2d(xhcl::tensor &src_device_tensor,
                            xhcl::tensor &dst_device_tensor, size_t size = 0,
                            size_t offset = 0);

XHCL_EXPORT void *item(xhcl::tensor &input_tensor);

XHCL_EXPORT xhcl::tensor index(
    xhcl::handle &handle, xhcl::tensor &input_tensor,
    const std::initializer_list<std::vector<int>> &vectors);

XHCL_EXPORT xhcl::tensor clone(xhcl::handle &handle,
                               xhcl::tensor &input_tensor);

XHCL_EXPORT void index_put(
    xhcl::handle &handle, xhcl::tensor &input_tensor,
    const std::initializer_list<std::vector<int>> &indices,
    xhcl::tensor &value_tensor, bool accumulate = false);

XHCL_EXPORT void index_select(xhcl::handle &handle, xhcl::tensor &input_tensor,
                              xhcl::tensor &output_tensor, size_t dim,
                              std::vector<int64_t> index);
/**
 * @brief Scatter 算子: 将 src 数据根据 index 散布到 dst 中
 * * @param handle 句柄
 * @param src    源数据张量
 * @param index  索引张量 
 * @param dst    目标张量 
 * @param dim    沿着哪个维度进行 scatter
 */
XHCL_EXPORT void scatter(xhcl::handle &handle,
                         xhcl::tensor &src_tensor,   // 要填入的数据 (Source/Updates)
                         xhcl::tensor &index_tensor, // 索引位置 (Indices)
                         xhcl::tensor &dst_tensor   // 目标容器 (Destination/Self)
                        );               
XHCL_EXPORT xhcl::tensor contiguous(xhcl::handle &handle,
                                    xhcl::tensor &input_tensor,
                                    xhcl::format_tag format);

XHCL_EXPORT void upsample_nearest_2d(xhcl::handle &handle,
                                     xhcl::tensor &input_tensor,
                                     xhcl::tensor &output_tensor, float h_scal,
                                     float w_scal);

XHCL_EXPORT void upsample_nearest_2d(xhcl::handle &handle,
                                     xhcl::tensor &input_tensor,
                                     xhcl::tensor &output_tensor,
                                     float scal_factor);

XHCL_EXPORT void upsample_nearest_2d(xhcl::handle &handle,
                                     xhcl::tensor &input_tensor,
                                     xhcl::tensor &output_tensor,
                                     std::vector<int64_t> aim_HW);

XHCL_EXPORT xhcl::tensor repeat(xhcl::handle &handle,
                                xhcl::tensor &input_tensor,
                                std::vector<int> repeats);

XHCL_EXPORT xhcl::tensor stack(xhcl::handle &handle,
                               xhcl::tensor &input0_tensor,
                               xhcl::tensor &input1_tensor, int dim);

XHCL_EXPORT void concat(xhcl::handle &handle,
                        std::vector<xhcl::tensor *> src_tensor_ptr,
                        xhcl::tensor &dst_tensor, xhcl::dim d);

XHCL_EXPORT void fill(xhcl::handle &handle, xhcl::tensor &input_tensor,
                      void *value);

XHCL_EXPORT void copy(xhcl::handle &handle, xhcl::tensor &input_tensor,
                      xhcl::tensor &output_tensor);

XHCL_EXPORT void zeros(xhcl::handle &handle, xhcl::tensor &input);

XHCL_EXPORT void ones(xhcl::handle &handle, xhcl::tensor &input);

XHCL_EXPORT void full(xhcl::handle &handle, xhcl::tensor &input, void *value);

XHCL_EXPORT xhcl::tensor full(xhcl::handle &handle, xhcl::dims dims,
                              xhcl::type type, xhcl::format_tag format,
                              void *value);

}  // namespace xhcl

#endif  // _XHCL_TENSOR_
