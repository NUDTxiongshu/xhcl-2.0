#ifndef __SYCL_HANDLE_CPP__
#define __SYCL_HANDLE_CPP__
#include "handle_impl.hpp"

namespace xhcl {

static void dev_info_update(::sycl::queue *sycl_queue, xhcl::device &device) {
  auto sycl_device = sycl_queue->get_device();
  auto dev_info = device.getDeviceInfo();
  dev_info->device_name = sycl_device.get_info<sycl::info::device::name>();
  dev_info->device_vendor = sycl_device.get_info<sycl::info::device::vendor>();
  dev_info->global_mem_size =
      sycl_device.get_info<sycl::info::device::global_mem_size>();
  dev_info->local_mem_size =
      sycl_device.get_info<sycl::info::device::local_mem_size>();
  dev_info->max_work_group_size =
      sycl_device.get_info<sycl::info::device::max_work_group_size>();
  dev_info->mem_align_size =
      sycl_device.get_info<sycl::info::device::global_mem_cache_line_size>();
  int max_work_item_dims =
      sycl_device.get_info<sycl::info::device::max_work_item_dimensions>();
  auto tmp_work_item_sizes =
      sycl_device.get_info<sycl::info::device::max_work_item_sizes<3>>();
  // max_dims = 3
  for (int i = 0; i < 3; i++) {
    dev_info->max_work_item_sizes[i] = tmp_work_item_sizes[i];
  }
}

void stream_attr_sycl_init(xhcl::device &device, void *sycl_queue_t[]) {
  DEBUG("stream_attr_sycl_init test!\n");
  auto dev = device.getDeviceType();
  if (dev == xhcl::device_type::DEFAULT) {
    auto sycl_queue = new ::sycl::queue(::sycl::default_selector_v,
                                        ::sycl::property::queue::in_order{});
    sycl_queue_t[0] = static_cast<void *>(sycl_queue);
    DEBUG("Running on %s\n", sycl_queue->get_device()
                                 .get_info<::sycl::info::device::name>()
                                 .c_str());
    dev_info_update(sycl_queue, device);
  } else if (dev == xhcl::device_type::NVIDIA 
            || dev == xhcl::device_type::AMD
            || dev == xhcl::device_type::INTEL) {
    auto sycl_queue = new ::sycl::queue(::sycl::gpu_selector_v,
                                        ::sycl::property::queue::in_order{});
    sycl_queue_t[0] = static_cast<void *>(sycl_queue);
    DEBUG("Running on %s\n", sycl_queue->get_device()
                                 .get_info<::sycl::info::device::name>()
                                 .c_str());
    dev_info_update(sycl_queue, device);
#ifdef NVIDIA_PLATFORM
    stream_attr_cuda_init(sycl_queue_t);
#elif defined(AMD_PLATFORM)
    stream_attr_rocm_init(sycl_queue_t);
#endif
  } else if (dev == xhcl::device_type::VAST) {
    // TODO(liuhao): later impl.
  }
}

void stream_attr_sycl_release(xhcl::device &device, void *sycl_queue_t[]) {
  auto dev = device.getDeviceType();
  if (sycl_queue_t[0] != nullptr) {
    auto delete_ptr = static_cast<::sycl::queue *>(sycl_queue_t[0]);
    delete delete_ptr;
    sycl_queue_t[0] = nullptr;
  } else {
    sycl_queue_t[0] = nullptr;
  }
  switch (dev) {
    case xhcl::device_type::NVIDIA:
#ifdef NVIDIA_PLATFORM
      stream_attr_cuda_release(sycl_queue_t);
#endif
      break;
    case xhcl::device_type::AMD:
#ifdef AMD_PLATFORM
      stream_attr_rocm_release(sycl_queue_t);
#endif
      break;
    case xhcl::device_type::VAST:
      // TODO(liuhao): later impl
      break;
    case xhcl::device_type::INTEL:
    default:
      break;
  }
}

}  // namespace xhcl

#endif  // __SYCL_HANDLE_CPP__
