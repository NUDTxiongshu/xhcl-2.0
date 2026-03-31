#ifndef __OP_BENCHMARK_HPP__
#define __OP_BENCHMARK_HPP__

#include <math.h>
#include <stdlib.h>
#include <sys/time.h>
#include <unistd.h>

#include <iomanip>
#include <iostream>
#include <random>
#include <type_traits>
#include <vector>

#include "xhcl/xhcl.hpp"
// used for data_type half
#ifdef CUDNN
#include <cuda.h>
#include <cuda_runtime.h>
#include <cudnn.h>
#include <cublas_v2.h>

#define CUDNN_CALL(func)                              \
  {                                                   \
    cudnnStatus_t status = (func);                    \
    if (status != CUDNN_STATUS_SUCCESS)               \
      printf("%s %d CUDNN: %s\n", __FILE__, __LINE__, \
             cudnnGetErrorString(func));              \
  }

#define CUDA_CALL(func)                                                      \
  {                                                                          \
    cudaError_t e = (func);                                                  \
    if (e != cudaSuccess)                                                    \
      printf("%s %d CUDA: %s\n", __FILE__, __LINE__, cudaGetErrorString(e)); \
  }
#endif

class ProgressBar {
 public:
  explicit ProgressBar(const char finish = '#', const char unfini = '.')
      : _flags("-\\|/"),
        _finish(finish),
        _progress_str(100, unfini),
        _cur_progress(0) {}

  void print_bar(const ushort n) {
    if (_cur_progress != 0 && n <= _cur_progress) {
      std::cerr << "\e[31merror\e[m: n(" << n << ") should > _cur_progress("
                << _cur_progress << ")" << std::endl;
      return;
    }
    for (ushort i = _cur_progress; i < n; i++) {
      _progress_str[i] = _finish;
    }
    _cur_progress = n;
    std::string f, p;
    if (n == 100) {
      f = "\e[1;32mOK\e[m";
      p = "\e[1;32m100%\e[m";
    } else {
      f = _flags[n % 4];
      p = std::to_string(n) + '%';
    }
    std::cout << std::unitbuf << '[' << f << ']' << '[' << _progress_str << ']'
              << '[' << p << "]" << '\r';
    if (n >= 100) {
      std::cout << std::endl;
    }
  }

 private:
  std::string _flags;
  std::string _progress_str;
  ushort _cur_progress;
  char _finish;
};

// Later todo
// class half {
//  public:
//   half() : value(0) {}
//   explicit half(float f) { value = floatToHalfBits(f); }

//   operator float() const { return halfBitsToFloat(value); }

//   friend std::ostream &operator<<(std::ostream &os, const half &h) {
//     return os << static_cast<float>(h);
//   }

//   static uint16_t floatToHalfBits(float f) {
//     uint32_t f_bits = *(reinterpret_cast<uint32_t *>(&f));
//     uint16_t sign = (f_bits >> 31) & 0x1;
//     int16_t exponent = (f_bits >> 23) & 0xFF;
//     uint32_t fraction = f_bits & 0x7FFFFF;
//     if (exponent == 0) return 0;  // Zero and subnormal handling

//     // Handling for NaN and infinities
//     if (exponent == 0xFF)
//       return (sign << 15) | (0x1F << 10) | (fraction ? 0x200 : 0);

//     // Normalized number handling
//     int16_t new_exponent = exponent - 127 + 15;
//     if (new_exponent <= 0) return 0;  // Underflow handling
//     if (new_exponent >= 0x1F)
//       return (sign << 15) | (0x1F << 10);  // Overflow handling

//     uint16_t half_bits
//         = (sign << 15) | (new_exponent << 10) | (fraction >> 13);
//     return half_bits;
//   }

//   static float halfBitsToFloat(uint16_t half_bits) {
//     uint32_t sign = (half_bits >> 15) & 0x1;
//     uint32_t exponent = (half_bits >> 10) & 0x1F;
//     uint32_t fraction = half_bits & 0x3FF;

//     uint32_t f_bits =
//         (sign << 31) | ((exponent + 127 - 15) << 23) | (fraction << 13);
//     return *(reinterpret_cast<float *>(&f_bits));
//   }

//   uint16_t value;
// };

namespace test_base {

enum class random_mode { normal, uniform, default_mode };
static unsigned int random_base = 0;

template <typename T>
bool ApproxEqual(const std::vector<T> &expected, const std::vector<T> &actual,
                 float tolerance = 1e-6) {
  printf(
      "==============================================Accuracy Test "
      "START===============================================\n");
  if (expected.size() != actual.size()) {
    printf("Size unmatched.\n");
    return false;
  }
  if (std::is_floating_point_v<T> || std::is_same_v<half, T>) {
    int percent_base = 0;
    int percent_cnt = expected.size() / 100;
    ProgressBar pb;
    for (size_t i = 0; i < expected.size(); ++i) {
      if (isnanf(actual[i]) || isnanf(expected[i])) {
        printf("Error! data has nan!\n");
        printf("expected[%zu] = %f\n", i, static_cast<float>(expected[i]));
        printf("actual[%zu] = %f\t", i, static_cast<float>(actual[i]));
        return false;
      }
      auto diff2 = std::fabs(expected[i] - actual[i]);
      if (std::fabs(expected[i]) < tolerance * 10 && diff2 > tolerance) {
        std::cout << std::fixed << std::setprecision(12) << "expected_value["
                  << i << "] :" << expected[i] << "\tactual_value[" << i
                  << "] :" << actual[i] << std::endl;
        return false;
      } else if (std::fabs(expected[i]) >= tolerance) {
        auto diff = std::fabs((expected[i] - actual[i]) / expected[i]);
        if (diff > tolerance) {
          std::cout << std::fixed << std::setprecision(12) << "expected_value["
                    << i << "] :" << expected[i] << "\tactual_value[" << i
                    << "] :" << actual[i] << std::endl;
          return false;
        }
      }
      if (i % percent_cnt == 0 && percent_base <= 100) {
        pb.print_bar(percent_base);
        percent_base++;
        usleep(10000);
      }
    }
  } else if (std::is_same_v<bool, T>) {
    for (size_t i = 0; i < expected.size(); ++i) {
      if (expected[i] != actual[i]) {
        std::cout << "expected_value[" << i << "] :" << expected[i]
                  << "\tactual_value[" << i << "] :" << actual[i] << std::endl;
        return false;
      }
    }
  } else if (std::is_same_v<int, T>) {
    for (size_t i = 0; i < expected.size(); ++i) {
      if (expected[i] != actual[i]) {
        std::cout << "expected_value[" << i << "] :" << expected[i]
                  << "\tactual_value[" << i << "] :" << actual[i] << std::endl;
        return false;
      }
    }
  }

  printf(
      "==============================================Accuracy Test "
      "PASS================================================\n");
  return true;
}

template <typename T>
void random_vector(std::vector<T> &vector, int top = 10, int low = -1,
                   random_mode mode = random_mode::default_mode) {
  random_base++;
  std::random_device rd;
  if (mode == test_base::random_mode::uniform) {
    std::default_random_engine eng(rd());
    std::uniform_real_distribution<> distr(low, top);

    for (int n = 0; n < vector.size(); ++n) {
      vector[n] = static_cast<T>(distr(eng));
    }
  } else if (mode == test_base::random_mode::normal) {
    static std::mt19937 mt(rd());
    std::normal_distribution<> distrib0(static_cast<float>(low),
                                        static_cast<float>(top));
    for (int i = 0; i < vector.size(); i++) {
      vector[i] = static_cast<T>(distrib0(mt));
    }
  } else if (mode == test_base::random_mode::default_mode) {
    // srand(time(0));
    float point_base = 10000.0f;
    // if (std::is_same_v<half, T>) {
    //   point_base = 1000.0f;
    // }
    unsigned int int_srand = time(0) + random_base;
    unsigned int point_srand = time(0) + random_base;
    static std::mt19937 mt(rd());
    std::uniform_int_distribution<> distrib(low, top);
    for (int i = 0; i < vector.size(); i++) {
      vector[i] = distrib(mt) % (top + 1) + rand_r(&point_srand) %
                                                static_cast<int>(point_base) /
                                                point_base;
    }
  }
}

static std::string data_size_calc(size_t size, int bpe, int precision = 100) {
  std::string data_str = " data_size: ";
  size_t data_size = size * bpe;
  if (data_size < 1024) {
    data_str += std::to_string(data_size) + "B";
  } else if (data_size >= 1024 && data_size < 1024 * 1024) {
    int data_size_i = data_size / 1024;
    float data_size_f = data_size / 1024.f;
    float data_size_res = data_size_f - data_size_i;
    int data_size_p = static_cast<int>(data_size_res * precision);
    data_str +=
        std::to_string(data_size_i) + "." + std::to_string(data_size_p) + "KB";
  } else if (data_size >= 1024 * 1024) {
    int data_size_i = data_size / (1024 * 1024);
    float data_size_f = data_size / (1024 * 1024.f);
    float data_size_res = data_size_f - data_size_i;
    int data_size_p = static_cast<int>(data_size_res * precision);
    data_str +=
        std::to_string(data_size_i) + "." + std::to_string(data_size_p) + "MB";
  }

  return data_str;
}

}  // namespace test_base

#endif  // __OP_BENCHMARK_HPP__
