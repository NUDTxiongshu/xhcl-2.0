#include "cpu_common.hpp"

namespace cpu_base {

void axpy(float alpha, std::vector<float> &x, int incx, std::vector<float> &y,
          int incy) {
  for (int i = 0; i < x.size(); i++) {
    auto x_idx = 1 + (i - 1) * incx;
    auto y_idx = 1 + (i - 1) * incy;
    if (x_idx < x.size() && y_idx < y.size()) {
      y[y_idx] += x[x_idx] * alpha;
    }
  }
}

}  // namespace cpu_base
