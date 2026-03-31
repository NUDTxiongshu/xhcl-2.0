#ifndef __XHCL_QUEUE__
#define __XHCL_QUEUE__

#include "xhcl/xhcl.hpp"

namespace xhcl {

typedef enum {
  mem_in = 0,
  mem_out,
  mem_inplace,
} mem_attr_t;

typedef enum {
  alpha = 0,
  beta,
} param_attr_t;

using mem_vec = std::vector<xhcl::buffer>;
using mem_map = std::map<xhcl::mem_attr_t, xhcl::mem_vec>;
using param_map = std::map<xhcl::param_attr_t, void *>;

class queue {
 public:
  explicit queue(xhcl::handle &handle);
  void init();
  void add_op(xhcl::op_base &op_base, xhcl::mem_map &mem_map,
              xhcl::param_map &param_map);
  void add_op(xhcl::op_base &op_base);
  void release();
  void run();
  ~queue();

 private:
  struct queue_member;
  std::unique_ptr<queue_member> _queue_member;
};
}  // namespace xhcl

#define ALPHA xhcl::param_attr_t::alpha
#define BETA xhcl::param_attr_t::beta
#define MEM_IN xhcl::mem_attr_t::mem_in
#define MEM_OUT xhcl::mem_attr_t::mem_out

#endif  // __XHCL_QUEUE__
