#ifndef _XHCL_BUFFER_
#define _XHCL_BUFFER_

#include "xhcl/debug.hpp"
#include "xhcl/export.hpp"
#include "xhcl/handle.hpp"
#define SYCL_PTR

namespace xhcl {

// 自定义对齐内存分配器
// template <typename T, size_t Alignment>
// class default_aligned_allocator {
//  public:
//   // static constexpr size_t alignment = 64;
//   using value_type = T;

//   default_aligned_allocator() noexcept = default;
//   ~default_aligned_allocator() noexcept = default;

//   T *allocate(std::size_t n) {
//     void *ptr;
//     if (posix_memalign(&ptr, Alignment, n * sizeof(T)) != 0) {
//       throw std::bad_alloc();
//     }
//     return static_cast<T *>(ptr);
//   }

//   void deallocate(T *p, std::size_t) noexcept { free(p); }
// };

class buffer {
 public:
  struct desc {
   public:
    explicit desc(xhcl::dims adims, xhcl::type atype,
                  xhcl::format_tag f_tag);

    ~desc();

    desc(const desc &other)
        : _dims(other._dims),
          _type(other._type),
          _format(other._format),
          _size(other._size) {
      DEBUG("buffer desc 拷贝构造\n");
    }

    desc &operator=(const desc &other) {
      DEBUG("buffer desc 赋值构造\n");
      if (this == &other) {
        return *this;
      } else {
        _dims = other._dims;
        _type = other._type;
        _format = other._format;
        _size = other._size;
      }
      return *this;
    }

    xhcl::dims getDims() const { return _dims; }
    xhcl::type getType() const { return _type; }
    xhcl::format_tag getFormat() const { return _format; }
    size_t getSize() const { return _size; }

   private:
    xhcl::dims _dims;
    xhcl::type _type;
    xhcl::format_tag _format;
    size_t _size;
  };

  buffer(handle &handle, buffer::desc &desc);

  buffer(handle &handle, void *hostPtr, buffer::desc &desc);

  ~buffer();

  buffer(const buffer &other)
      : _desc(other._desc),
        _handle(other._handle),
        _buffer(other._buffer),
        _cudnn_desc(other._cudnn_desc),
        _ref_cnt(other._ref_cnt) {
    DEBUG("拷贝构造buffer\n");
    (*_ref_cnt)++;
  }

  buffer(buffer &&other)
      : _desc(other._desc),
        _handle(other._handle),
        _buffer(other._buffer),
        _cudnn_desc(other._cudnn_desc),
        _ref_cnt(other._ref_cnt) {
    DEBUG("移动拷贝构造buffer\n");
    other._buffer = nullptr;
    (*_ref_cnt)++;
  }

  buffer &operator=(const buffer &other) {
    DEBUG("赋值构造buffer\n");
    if (this != &other) {
      this->_desc = other._desc;
      this->_handle = other._handle;
      this->_buffer = other._buffer;
      this->_cudnn_desc = other._cudnn_desc;
      this->_ref_cnt = other._ref_cnt;
      (*_ref_cnt)++;
    }
    return *this;
  }

  buffer &operator=(buffer &&other) {
    DEBUG("移动赋值构造buffer\n");
    return *this;
  }

  buffer::desc getBufferDesc() const { return _desc; }
  handle getHandle() const { return _handle; }
  void *getBuffer() const { return _buffer; }
  void *getCudnnDesc() const { return _cudnn_desc; }
  void free();

  // Data Transfer
  void dataTransfer(const handle::stream &stream, float *dstPtr,
                    trans_direct en) const;
  void dataTransfer(const handle::stream &stream, int *dstPtr,
                    trans_direct en) const;
  void dataTransfer(const handle::stream &stream, bool *dstPtr,
                    trans_direct en) const;

 private:
  buffer::desc _desc;
  handle &_handle;
  void *_buffer = nullptr;
  void *_cudnn_desc = nullptr;
  int *_ref_cnt;
};

XHCL_EXPORT void memcpy_d2h(xhcl::buffer &device_buffer, void *host_ptr,
                               size_t size = 0, size_t offset = 0);

XHCL_EXPORT void memcpy_h2d(void *host_ptr, xhcl::buffer &device_buffer,
                               size_t size = 0, size_t offset = 0);

XHCL_EXPORT void fill(xhcl::buffer &buffer, void *value,
                         size_t count = 0);

XHCL_EXPORT void zeros(xhcl::buffer &buffer);

XHCL_EXPORT void ones(xhcl::buffer &buffer);

XHCL_EXPORT void copy(xhcl::buffer &src_buffer,
                         xhcl::buffer &dst_buffer);

XHCL_EXPORT xhcl::buffer full(xhcl::handle &handle,
                                    xhcl::buffer::desc &desc, void *value);

XHCL_EXPORT void full(xhcl::buffer &buffer, void *value);

XHCL_EXPORT xhcl::buffer concat(xhcl::handle &handle,
                                      xhcl::buffer *src_buffer_ptr[],
                                      size_t tensor_num, dim d = 0);

XHCL_EXPORT void concat(xhcl::handle &handle,
                           xhcl::buffer *src_buffer_ptr[], size_t tensor_num,
                           xhcl::buffer &dst_buffer, dim d = 0);

// for usm time use test
XHCL_EXPORT void remainder(xhcl::handle &handle,
                              xhcl::buffer &input0_buffer,
                              xhcl::buffer &input1_buffer,
                              xhcl::buffer &output_buffer);
}  // namespace xhcl

#endif  // _XHCL_BUFFER_
