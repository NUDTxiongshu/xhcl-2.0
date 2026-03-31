#include <stdlib.h>

#include <random>
#include <type_traits>

#include "cpu_common.hpp"
#include "time.h"

namespace cpu_base {
// template <>
// void random_vector(std::vector<float> &vector, int top) {
//   std::random_device rd;
//   static std::mt19937 mt(rd());
//   std::normal_distribution<> distrib0(1.0f, static_cast<float>(top));
//   // std::normal_distribution<> distrib1(0, 100);

//   float decimal = 0.0f;
//   int tmp = 0;
//   for (int i = 0; i < vector.size(); i++) {
//     tmp = distrib0(mt);

//     vector[i] = tmp;
//   }
// }

static unsigned int random_base = 0;

template void random_vector(std::vector<float> &vector, int top, int low,
                            cpu_base::random_mode mode);

template void random_vector(std::vector<half> &vector, int top, int low,
                            cpu_base::random_mode mode);

template void random_vector(std::vector<int> &vector, int top, int low,
                            cpu_base::random_mode mode);
template void random_vector(std::vector<int16_t> &vector, int top, int low,
                            cpu_base::random_mode mode);
template void random_vector(std::vector<int8_t> &vector, int top, int low,
                            cpu_base::random_mode mode);
template void random_vector(std::vector<xhcl::bfloat16> &vector, int top,
                            int low, cpu_base::random_mode mode);

template <typename T>
void random_vector(std::vector<T> &vector, int top, int low,
                   cpu_base::random_mode mode) {
  random_base++;
  std::random_device rd;
  if (mode == cpu_base::random_mode::uniform) {
    std::default_random_engine eng(rd());
    std::uniform_real_distribution<> distr(low, top);

    for (int n = 0; n < vector.size(); ++n) {
      vector[n] = static_cast<T>(distr(eng));
    }
  } else if (mode == cpu_base::random_mode::normal) {
    static std::mt19937 mt(rd());
    std::normal_distribution<> distrib0(static_cast<float>(low),
                                        static_cast<float>(top));
    for (int i = 0; i < vector.size(); i++) {
      vector[i] = static_cast<T>(distrib0(mt));
    }
  } else if (mode == cpu_base::random_mode::default_mode) {
    // srand(time(0));
    float point_base = 10000.0f;
    if (std::is_same_v<half, T>) {
      point_base = 1000.0f;
    }
    unsigned int int_srand = time(0) + random_base;
    unsigned int point_srand = time(0) + random_base;
    static std::mt19937 mt(rd());
    std::uniform_int_distribution<> distrib(low, top);
    for (int i = 0; i < vector.size(); i++) {
      vector[i] = distrib(mt) % (top + 1) + rand_r(&point_srand) %
                                                static_cast<int>(point_base) /
                                                point_base;
    }
  } else if (mode == cpu_base::random_mode::max_mode) {
    // srand(time(0));
    float point_base = 10000.0f;
    if (std::is_same_v<half, T>) {
      point_base = 1000.0f;
    }
    unsigned int int_srand = time(0) + random_base;
    unsigned int point_srand = time(0) + random_base;
    static std::mt19937 mt(rd());
    std::uniform_int_distribution<> distrib(low, top);
    for (int i = 0; i < vector.size(); i++) {
    ifsame:
      vector[i] = distrib(mt) % (top + 1) + rand_r(&point_srand) %
                                                static_cast<int>(point_base) /
                                                point_base;
      for (int j = 0; j < i; j++) {
        if (vector[j] == vector[i]) {
          goto ifsame;
        }
      }
    }
  }
}

void random_testsize(std::vector<int> &vector, xhcl::type datatype,
                     int size_limit, int n_top, int other_top) {
  if (vector.size() != 4) {
    printf("Wrong! Only for 4D Data!");
    return;
  }
  int bpe = 0;
  switch (datatype) {
    case xhcl::type::FP32:
      bpe = sizeof(float);
      break;
    case xhcl::type::FP16:
      bpe = sizeof(half);
      break;
    case xhcl::type::INT32:
      bpe = sizeof(int);
      break;
    default:
      printf("Not support data type!\n");
      return;
  }
  std::random_device rd;
  std::default_random_engine eng(rd());
  std::uniform_int_distribution<> distr_n(1, n_top);
  std::uniform_int_distribution<> distr_other(1, other_top);

  size_t size = 1;
  size_t GB_base = 1024 * 1024 * 1024;
  do {
    size = 1;
    vector[0] = distr_n(eng);
    vector[1] = distr_other(eng);
    vector[2] = distr_other(eng);
    vector[3] = distr_other(eng);
    for (int i = 0; i < vector.size(); i++) {
      size *= vector[i];
    }
    size = size * bpe;  // GB
  } while (size > size_limit * GB_base);
}

int random_1d_testsize(int min_limit, int max_limit) {
  std::random_device rd;
  std::default_random_engine eng(rd());
  std::uniform_int_distribution<> distr(min_limit, max_limit);
  return distr(eng);
}

}  // namespace cpu_base
