#ifndef __DEVICE_HPP__
#define __DEVICE_HPP__

#include "xhcl/base.hpp"
#include "xhcl/debug.hpp"
#include "xhcl/types.hpp"

namespace xhcl {

enum class device_type : uint16_t { NVIDIA, HYGON, AMD, VAST, INTEL, DEFAULT };

class device_info {
 public:
  std::string device_name = "default";
  std::string device_vendor = "default";
  size_t global_mem_size = 1;
  size_t local_mem_size = 1;
  size_t mem_align_size = 1;
  int max_work_group_size = 1;
  int max_work_item_sizes[3] = {1, 1, 1};
  int device_id = 0;
};

class device {
 public:
  explicit device(xhcl::device_type dev_type = xhcl::device_type::NVIDIA);

  xhcl::device_type getDeviceType();
  std::shared_ptr<xhcl::device_info> getDeviceInfo();
  void printDeviceInfo();

 private:
  xhcl::device_type _dev_type = xhcl::device_type::DEFAULT;
  std::shared_ptr<xhcl::device_info> _dev_info;
};

}  // namespace xhcl

#endif  // __DEVICE_HPP__
