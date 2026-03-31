#ifndef _QUEUE_CPP_
#define _QUEUE_CPP_
#include "queue.hpp"
#include "common_impl.hpp"
#include "op_common.hpp"
#include "sycl_common_impl.hpp"
#include "cuda_common_impl.hpp"

std::unordered_set<xhcl::op_t> cudnn_func_table = {
    xhcl::op_t::relu, xhcl::op_t::sigmoid, xhcl::op_t::tanh};

namespace xhcl {

class op_wait : public op_base {
 public:
  explicit op_wait(xhcl::handle& handle)
      : desc_(xhcl::op_base::desc(handle)),
        xhcl::op_base(desc_),
        handle_(handle) {}

  explicit op_wait(xhcl::op_wait& other)
      : op_base(other), desc_(other.desc_), handle_(other.handle_) {}

  ~op_wait() {}

  void run() override { cudaDeviceSynchronize(); };

 private:
  xhcl::op_base::desc desc_;
  xhcl::handle& handle_;
};

// ----------------------- queue memeber ------------------------------
struct xhcl::queue::queue_member {
 public:
  explicit queue_member(xhcl::handle& handle);
  // TODO(Liuhao)
  ~queue_member();

  void if_add_op_wait(xhcl::op_base* op_base) {
    if (this->ops_order_.size() > 0) {
      auto op_type_head = ops_order_.back()->getOpType();
      auto op_type_now = op_base->getOpType();
      auto it_head = cudnn_func_table.find(op_type_head);
      auto it_now = cudnn_func_table.find(op_type_now);
      bool head_flag = (it_head != cudnn_func_table.end());
      bool now_flag = (it_now != cudnn_func_table.end());
      if (head_flag == true && now_flag == false) {
        ops_order_.push_back(this->op_wait);
        if (!mem_order_.empty()) {
          auto mem_back = mem_order_.back();
          auto param_back = param_order_.back();
          mem_order_.push_back(mem_back);
          param_order_.push_back(param_back);
        }
      }
    }
  }

  void init() {}
  void add_op(xhcl::op_base* op_base, xhcl::mem_map* mem_map,
              xhcl::param_map* param_map);
  void add_op(xhcl::op_base* op_base);
  // TODO(Liuhao)
  void release() {}

  void run();

 private:
  xhcl::handle& handle_;
  xhcl::op_wait* op_wait;
  std::vector<xhcl::op_base*> ops_order_;
  std::vector<xhcl::mem_map*> mem_order_;
  std::vector<xhcl::param_map*> param_order_;
  std::vector<xhcl::op_common*> ops_common_order_;
};

xhcl::queue::queue_member::queue_member(xhcl::handle& handle)
    : handle_(handle) {
  op_wait = new xhcl::op_wait(handle);
}

xhcl::queue::queue_member::~queue_member() {}

void xhcl::queue::queue_member::add_op(xhcl::op_base* op_base,
                                          xhcl::mem_map* mem_map,
                                          xhcl::param_map* param_map) {
  if (ops_order_.empty()) {
    auto handle = op_base->getDesc().getHandle();
    handle.sync();
  }
  this->if_add_op_wait(op_base);
  ops_order_.push_back(op_base);
  mem_order_.push_back(mem_map);
  param_order_.push_back(param_map);
}

void xhcl::queue::queue_member::add_op(xhcl::op_base* op_base) {
  if (ops_order_.empty()) {
    auto handle = op_base->getDesc().getHandle();
    handle.sync();
  }
  this->if_add_op_wait(op_base);
  ops_order_.push_back(op_base);
}

void xhcl::queue::queue_member::run() {
  int ops_size = ops_order_.size();
  if (mem_order_.empty() == false) {
    int mem_size = mem_order_.size();
    int param_size = param_order_.size();
    if (ops_size != mem_size) {
      throw size_error("xhcl", "queue::run()", "error ops_size & mem_size!");
    }
    for (int i = 0; i < ops_size; i++) {
      auto ops = (ops_order_[i]);
      auto ops_desc = ops->getDesc();
      auto mem_in_vec = (*mem_order_[i]).at(MEM_IN);
      auto mem_out_vec = (*mem_order_[i]).at(MEM_OUT);
      auto alpha = (*param_order_[i]).at(ALPHA);
      auto beta = (*param_order_[i]).at(BETA);

      auto stream = ops_desc.getHandle().getStream();

      ops->run(stream, (mem_in_vec[0]), (mem_out_vec[0]), alpha, beta);
    }
  } else {
    for (int i = 0; i < ops_size; i++) {
      auto ops = (ops_order_[i]);
      ops->run();
    }
  }
}
// ----------------------- queue ------------------------------
xhcl::queue::queue(xhcl::handle& handle)
    : _queue_member(new queue_member(handle)) {}
xhcl::queue::~queue() {}

void xhcl::queue::init() { _queue_member->init(); }

void xhcl::queue::add_op(xhcl::op_base& op_base,
                            xhcl::mem_map& mem_map,
                            xhcl::param_map& param_map) {
  _queue_member->add_op(&op_base, &mem_map, &param_map);
}

void xhcl::queue::add_op(xhcl::op_base& op_base) {
  _queue_member->add_op(&op_base);
}

void xhcl::queue::release() { _queue_member->release(); }
void xhcl::queue::run() { _queue_member->run(); }

}  // namespace xhcl

#endif  // _QUEUE_CPP_
