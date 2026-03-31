#ifndef _XHCL_HANDLE_
#define _XHCL_HANDLE_

#include "xhcl/debug.hpp"
#include "xhcl/device.hpp"
#include "xhcl/exception.hpp"
#include "xhcl/types.hpp"

#ifdef SET_DEVICE_CUDA
#define DEFAULT_DEV xhcl::device_type::NVIDIA
#elif defined(SET_DEVICE_ROCM)
#define DEFAULT_DEV xhcl::device_type::AMD
#elif defined(SET_DEVICE_ONEAPI)
#define DEFAULT_DEV xhcl::device_type::INTEL
#elif defined(SET_DEVICE_VUCA)
#define DEFAULT_DEV xhcl::device_type::VAST
#else
#define DEFAULT_DEV xhcl::device_type::DEFAULT
#endif

namespace xhcl {

class handle {
 public:
  class stream {
   public:
    explicit stream(handle& handle);
    ~stream();

    void** getSyclQueue() const;

    void init_temp_mem(size_t size, xhcl::type d_type);
    void release_temp_mem();
    void* get_temp_mem();

    void sync();
    void destroy();

   private:
    class stream_attr;
    std::shared_ptr<stream_attr> stream_attr_impl;
  };

  explicit handle(xhcl::device device = xhcl::device(DEFAULT_DEV),
                  int device_id = 0, int stream_max = 1);

  handle(const handle& other)
      : _device(other._device), _device_id(other._device_id) {
    DEBUG("handle 拷贝构造\n");
    stream_vec = other.stream_vec;
  }

  // handle(handle&& other) {
  //   DEBUG("handle 移动拷贝构造\n");
  //   this->_device = other._device;
  //   this->_device_id = other._device_id;
  //   this->stream_vec = other.stream_vec;
  // }

  // handle& operator=(const handle& other) {
  //   DEBUG("handle 赋值构造\n");
  //   this->_device = other._device;
  //   this->_device_id = other._device_id;
  //   this->stream_vec = other.stream_vec;
  //   return *this;
  // }

  // handle& operator=(const handle&& other) {
  //   DEBUG("handle 移动赋值构造\n");
  //   this->_device = other._device;
  //   this->_device_id = other._device_id;
  //   this->stream_vec = other.stream_vec;

  //   return *this;
  // }

  ~handle();

  void init_temp_mem(size_t size, xhcl::type d_type, int stream_id = 0);
  void release_temp_mem(int stream_id = 0);
  void* get_temp_mem(int stream_id = 0);

  xhcl::device getDevice() const { return _device; }
  int getDeviceId() const { return _device_id; }
  handle::stream& getStream(int stream_id = 0);

  void sync();
  void destroy();
  // void printFuncTable();
  // const std::unordered_map<std::string, std::string>& getFuncTable() {
  //   return _func_table;
  // }

 private:
  xhcl::device _device;
  int _device_id;
  std::vector<stream> stream_vec;
};

void func_table_init(std::unordered_map<std::string, std::string>& func_table,
                     xhcl::device& device);

}  // namespace xhcl

#endif  // _XHCL_HANDLE_
