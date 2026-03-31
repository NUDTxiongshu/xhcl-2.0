#ifndef _HANDLE_CPP_
#define _HANDLE_CPP_
#include "handle_impl.hpp"

namespace xhcl {

class handle::stream::stream_attr {
 public:
  explicit stream_attr(handle &handle) {
    DEBUG("stream_attr construct!\n");
    device = handle.getDevice();
    stream_attr_sycl_init(device, sycl_queue_t);
  }

  ~stream_attr() {
    if (!temp_mem.empty()) {
      for (int i = 0; i < temp_mem.size(); i++) {
        void *delete_ptr = temp_mem[i];
        ::sycl::queue *sycl_queue =
            static_cast<::sycl::queue *>(sycl_queue_t[0]);
        ::sycl::free(delete_ptr, *sycl_queue);
      }
      temp_mem.clear();
    }
    stream_attr_sycl_release(device, sycl_queue_t);
  }

  void init_temp_mem(size_t size, xhcl::type d_type) {
    ::sycl::queue *sycl_queue = static_cast<::sycl::queue *>(sycl_queue_t[0]);
    auto bpe = size_of_data_type(d_type);
    void *temp_data_ptr = ::sycl::malloc_device(size * bpe, *sycl_queue);
    temp_mem.push_back(temp_data_ptr);
  }

  void release_temp_mem() {
    if (!temp_mem.empty()) {
      for (int i = 0; i < temp_mem.size(); i++) {
        void *delete_ptr = temp_mem[i];
        ::sycl::queue *sycl_queue =
            static_cast<::sycl::queue *>(sycl_queue_t[0]);
        ::sycl::free(delete_ptr, *sycl_queue);
      }
      temp_mem.clear();
    }
  }

  void *get_temp_mem() {
    if (!temp_mem.empty()) {
      return temp_mem.back();
    }
    throw stream_not_init("xhcl", "get_temp_mem",
                          "please init_temp_mem first!");
    return nullptr;
  }

  void destory() {
    if (!temp_mem.empty()) {
      for (int i = 0; i < temp_mem.size(); i++) {
        void *delete_ptr = temp_mem[i];
        ::sycl::queue *sycl_queue =
            static_cast<::sycl::queue *>(sycl_queue_t[0]);
        ::sycl::free(delete_ptr, *sycl_queue);
      }
      temp_mem.clear();
    }
    stream_attr_sycl_release(device, sycl_queue_t);
  }

  void sync() {
    if (sycl_queue_t[0] != nullptr) {
      auto sycl_queue = static_cast<::sycl::queue *>(sycl_queue_t[0]);
      sycl_queue->wait();
    }
  }

  void **getSyclQueue() { return sycl_queue_t; }

 private:
  //-------------------------------------
  // sycl_queue_t[0] for ::sycl::queue;
  // sycl_queue_t[1] for cudnnHandle;
  // sycl_queue_t[2] for cublasHandle;
  //-------------------------------------
  void *sycl_queue_t[3] = {nullptr, nullptr, nullptr};
  // std::atomic<int> *_use_count = nullptr;
  // std::atomic<bool> *_is_destroy = nullptr;
  std::vector<void *> temp_mem;
  xhcl::device device;
};

handle::stream::stream(handle &handle) {
  DEBUG("stream construct!\n");
  stream_attr_impl = std::make_shared<stream_attr>(handle);
}

handle::stream::~stream() {}

void **handle::stream::getSyclQueue() const {
  if (stream_attr_impl->getSyclQueue() == nullptr) {
    throw stream_not_init("xhcl", "getSyclQueue", "Invalid!");
  }
  return stream_attr_impl->getSyclQueue();
}

void handle::stream::init_temp_mem(size_t size, xhcl::type d_type) {
  stream_attr_impl->init_temp_mem(size, d_type);
}

void handle::stream::release_temp_mem() {
  stream_attr_impl->release_temp_mem();
}

void *handle::stream::get_temp_mem() {
  return stream_attr_impl->get_temp_mem();
}

void handle::stream::destroy() { stream_attr_impl->destory(); }

void handle::stream::sync() { stream_attr_impl->sync(); }

handle::handle(device dev, int device_id, int stream_max)
    : _device(dev), _device_id(device_id) {
  DEBUG("handle construct!\n");
  for (int i = 0; i < stream_max; i++) {
    stream_vec.emplace_back(handle::stream(*this));
  }
  func_register(*this, _device);
#ifdef DEBUG_MODE
  _device.printDeviceInfo();
#endif
}

handle::~handle() {}

handle::stream &handle::getStream(int stream_id) {
  if (this->stream_vec.empty()) {
    throw stream_not_init("xhcl", "handle", "please creatStrem first!");
  } else if (stream_id > stream_vec.size() - 1 || stream_id < 0) {
    throw index_out_of_bounds("xhcl", "handle", "please ensure the index!");
  } else {
    return stream_vec[stream_id];
  }
}

void handle::init_temp_mem(size_t size, xhcl::type d_type, int stream_id) {
  if (!stream_vec.empty() && stream_id < stream_vec.size()) {
    stream_vec[stream_id].init_temp_mem(size, d_type);
  } else {
    throw index_out_of_bounds("xhcl", "handle::init_temp_mem",
                              "please ensure the index!");
  }
}

void handle::release_temp_mem(int stream_id) {
  if (!stream_vec.empty() && stream_id < stream_vec.size()) {
    stream_vec[stream_id].release_temp_mem();
  } else {
    throw index_out_of_bounds("xhcl", "handle::relase_temp_mem",
                              "please ensure the index!");
  }
}

void *handle::get_temp_mem(int stream_id) {
  if (!stream_vec.empty() && stream_id < stream_vec.size()) {
    return stream_vec[stream_id].get_temp_mem();
  } else {
    throw index_out_of_bounds("xhcl", "handle::get_temp_mem",
                              "please ensure the index!");
  }
}

// void handle::printFuncTable() {
//   if (_func_table.empty()) {
//     printf("func_table no init!\n");
//     return;
//   }
//   printf("func_table_list = {\n");
//   for (auto it = _func_table.begin(); it != _func_table.end(); it++) {
//     printf("\t\t%s: %s\n", (it->first).c_str(), (it->second).c_str());
//   }
//   printf("\t}\n");
// }

void handle::destroy() {
  if (stream_vec.empty()) {
    throw stream_not_init("xhcl", "handle", "please creatStrem first!");
  } else {
    for (auto &stream : stream_vec) {
      stream.destroy();
    }
  }
}

void handle::sync() {
  if (stream_vec.empty()) {
    throw stream_not_init("xhcl", "handle", "please creatStrem first!");
  } else {
    for (auto &stream : stream_vec) {
      stream.sync();
    }
  }
}

}  // namespace xhcl

#endif  // _HANDLE_CPP_
