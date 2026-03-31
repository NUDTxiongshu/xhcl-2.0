#ifndef __DEVICE_CPP__
#define __DEVICE_CPP__
#include "xhcl/device.hpp"

#include "CL/sycl.hpp"

namespace xhcl {

device::device(xhcl::device_type dev_type) {
  _dev_type = dev_type;
  _dev_info = std::make_shared<xhcl::device_info>();
}

xhcl::device_type device::getDeviceType() { return _dev_type; }

std::shared_ptr<xhcl::device_info> device::getDeviceInfo() { return _dev_info; }

void device::printDeviceInfo() {
  std::cout << "\tDevice Name: " << _dev_info->device_name << "\n"
            << "\tVendor: " << _dev_info->device_vendor
            << "\n"
            // << "\tMax Compute Units: "
            // << dev.get_info<sycl::info::device::max_compute_units>() << "\n"
            // << "\tMax Work Item Dimensions: "
            // << dev.get_info<sycl::info::device::max_work_item_dimensions>()
            // << "\n"
            << "\tGlobal Memory Size: " << _dev_info->global_mem_size
            << " Bytes\n"
            << "\tLocal Memory Size: " << _dev_info->local_mem_size
            << " Bytes\n"
            << "\tMax Work Group Size: " << _dev_info->max_work_group_size
            << "\n"
            << "\tGlobal Mem Cache Line Size: " << _dev_info->mem_align_size
            << " Bytes\n";
  std::cout << "\tMax Work Item Sizes: "
            << "[" << _dev_info->max_work_item_sizes[0] << ", "
            << _dev_info->max_work_item_sizes[1] << ", "
            << _dev_info->max_work_item_sizes[2] << "]\n";
  std::cout << "\n";
}

}  // namespace xhcl

#endif  // __DEVICE_CPP__
