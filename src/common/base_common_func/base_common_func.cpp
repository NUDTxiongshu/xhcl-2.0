#ifndef __BASE_COMMON_FUNC_CPP__
#define __BASE_COMMON_FUNC_CPP__

// #include "xhcl/buffer.hpp"
#include "xhcl/common.hpp"

namespace xhcl {

void allocateResourceWay(size_t localmem_max_size /*Byte*/,
                         size_t src_local_size /*elementsize*/,
                         size_t* zoom, int bpe, size_t extra) {
  size_t element_max_size = localmem_max_size / bpe;
  *zoom = 1;
  if (src_local_size < element_max_size) {
    *zoom = 1;
  } else {
    *zoom = (src_local_size + extra) % element_max_size == 0
                          ? (src_local_size + extra) / element_max_size
                          : (src_local_size + extra) / element_max_size + 1;
  }
}

}  // namespace xhcl

#endif  // __BASE_COMMON_FUNC_CPP__
