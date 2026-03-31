#ifndef __DEBUG_HPP__
#define __DEBUG_HPP__
#include "xhcl/base.hpp"

#ifdef DEBUG_MODE
#define DEBUG(format, ...) \
  printf("[%s:%d->%s] " format, __FILE__, __LINE__, __func__, ##__VA_ARGS__)

#else
#define DEBUG(format, ...)
#endif

#endif  // __DEBUG_HPP__
