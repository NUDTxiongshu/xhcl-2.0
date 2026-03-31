#ifndef __COMMON_IMPL_HPP__
#define __COMMON_IMPL_HPP__

#include "xhcl/debug.hpp"

typedef enum { CUDA, SYCL, ROCM } sync_type_t;

#define VEC_SIZE 4
#define VEC_FLOAT 4
#define MAX_GROUP_SIZE 1024
#define MAX_GROUP_NUM 256
// maybe use
#define OFFSET(row, col, ld) ((row) * (ld) + (col))

#define FETCH_FLOAT4(pointer) \
  (reinterpret_cast<::sycl::float4 *>(&(pointer))[0])

#define FETCH_HALF4(pointer) (reinterpret_cast<::sycl::half4 *>(&(pointer))[0])
#define FETCH_HALF2(pointer) (reinterpret_cast<::sycl::half2 *>(&(pointer))[0])

#define FETCH_INT4(pointer) (reinterpret_cast<::sycl::int4 *>(&(pointer))[0])
#define FETCH_INT(pointer) (reinterpret_cast<int *>(&(pointer))[0])

#define ALIGNUP(base, align_size) \
  ((base) + (align_size) - 1) / (align_size) * (align_size)

// struct bfloat16 {
//   uint16_t value;  // 16-bit integer to store the bf16 value

//   // 构造函数：从 float 转换为 bf16
//   bfloat16(float f) {
//     // 使用 IEEE 754 的 float 表示法进行转换
//     uint32_t float_bits;
//     std::memcpy(&float_bits, &f, sizeof(f));

//     // 提取符号、指数和尾数部分
//     uint32_t sign = (float_bits >> 31) & 0x1;       // 1位符号
//     uint32_t exponent = (float_bits >> 23) & 0xFF;  // 8位指数
//     uint32_t mantissa = float_bits & 0x7FFFFF;      // 23位尾数

//     // 计算 bf16 的指数和尾数
//     uint8_t bf16_exponent =
//         static_cast<uint8_t>(exponent - 127 + 127);  // 对应 IEEE 754 规范
//     uint16_t bf16_mantissa =
//         static_cast<uint16_t>(mantissa >> 16);  // 只取高7位

//     // 将结果组合到一起
//     value = (sign << 15) | (bf16_exponent << 7) | bf16_mantissa;
//   }

//   // 获取该 bf16 对应的 float 值
//   float to_float() const {
//     uint32_t sign = (value >> 15) & 0x1;
//     uint32_t exponent = (value >> 7) & 0xFF;
//     uint32_t mantissa = value & 0x7F;

//     // 如果指数全为0，表示是零或次正规数（subnormal），需要特殊处理
//     if (exponent == 0) {
//       if (mantissa == 0) {
//         return 0.0f;  // 0的情况
//       } else {
//         // 次正规数处理：尾数需要添加前导1
//         return std::ldexp(static_cast<float>(mantissa), -126);
//       }
//     }

//     // 正常情况
//     uint32_t float_bits =
//         (sign << 31) | ((exponent + 127) << 23) | (mantissa << 16);
//     float f;
//     std::memcpy(&f, &float_bits, sizeof(f));
//     return f;
//   }

//   // 显示 bf16 的二进制表示
//   void print() const {
//     std::cout << "bf16: " << std::bitset<16>(value) << std::endl;
//   }

//   // 显示 bf16 的浮点值
//   void print_float() const {
//     std::cout << "Float value: " << to_float() << std::endl;
//   }
// };

#endif  // __COMMON_IMPL_HPP__
