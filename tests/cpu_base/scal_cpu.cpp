#include "cpu_common.hpp"

namespace cpu_base {

void scal(float alpha, std::vector<float> &x, int incx) {
  for (int i = 0; i < x.size(); i++) {
    auto idx = 1 + (i - 1) * incx;
    if (idx < x.size()) {
      x[idx] = x[idx] * alpha;
    }
  }
}

}  // namespace cpu_base
