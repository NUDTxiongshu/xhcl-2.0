#ifndef _XHCL_EXCEPTIONS_HPP_
#define _XHCL_EXCEPTIONS_HPP_

#include "xhcl/base.hpp"
#include "xhcl/device.hpp"
#include "xhcl/types.hpp"
// These are xhcl Specification exceptions

namespace xhcl {
class exception : public std::exception {
  std::string msg_;

 public:
  exception(const std::string &domain, const std::string &function,
            const std::string &info = "")
      : std::exception() {
    msg_ =
        std::string("xhcl: ") + domain +
        ((domain.length() != 0 && function.length() != 0) ? "/" : "") +
        function +
        ((info.length() != 0)
             ? (((domain.length() + function.length() != 0) ? ": " : "") + info)
             : "");
  }

  const char *what() const noexcept { return msg_.c_str(); }
};

class unsupported_device : public xhcl::exception {
 public:
  unsupported_device(const std::string &domain, const std::string &function)
      : xhcl::exception(domain, function, "device is not supported") {}
};

class nullptr_error : public xhcl::exception {
 public:
  nullptr_error(const std::string &domain, const std::string &function)
      : xhcl::exception(domain, function, "ptr is nullptr!") {}
};

class host_bad_alloc : public xhcl::exception {
 public:
  host_bad_alloc(const std::string &domain, const std::string &function)
      : xhcl::exception(domain, function, "cannot allocate memory on host") {}
};

class device_bad_alloc : public xhcl::exception {
 public:
  device_bad_alloc(const std::string &domain, const std::string &function,
                   const xhcl::device_type &device_ty)
      : xhcl::exception(domain, function, "cannot allocate memory on ") {
  } /* + device.get_info<sycl::info::device::name>() */
};

class stream_not_init : public xhcl::exception {
 public:
  stream_not_init(const std::string &domain, const std::string &function,
                  const std::string &info = "")
      : xhcl::exception(domain, function, info) {}
};

class index_out_of_bounds : public xhcl::exception {
 public:
  index_out_of_bounds(const std::string &domain, const std::string &function,
                      const std::string &info = "")
      : xhcl::exception(domain, function, info) {}
};

class size_error : public xhcl::exception {
 public:
  size_error(const std::string &domain, const std::string &function,
             const std::string &info = "")
      : xhcl::exception(domain, function, info) {}
};

class unimplemented : public xhcl::exception {
 public:
  unimplemented(const std::string &domain, const std::string &function,
                const std::string &info = "")
      : xhcl::exception(domain, function,
                        "function is not implemented " + info) {}
};

class type_error : public xhcl::exception {
 public:
  type_error(const std::string &domain, const std::string &function,
             const std::string &info = "")
      : xhcl::exception(domain, function, "type_error: " + info) {}
};

class invalid_argument : public xhcl::exception {
 public:
  invalid_argument(const std::string &domain, const std::string &function,
                   const std::string &info = "")
      : xhcl::exception(domain, function, "invalid argument " + info) {}
};

class uninitialized : public xhcl::exception {
 public:
  uninitialized(const std::string &domain, const std::string &function,
                const std::string &info = "")
      : xhcl::exception(domain, function,
                        "handle/descriptor is not initialized " + info) {}
};

class computation_error : public xhcl::exception {
 public:
  computation_error(const std::string &domain, const std::string &function,
                    const std::string &info = "")
      : xhcl::exception(domain, function,
                        "computation error" +
                            ((info.length() != 0) ? (": " + info) : "")) {}
};

class batch_error : public xhcl::exception {
 public:
  batch_error(const std::string &domain, const std::string &function,
              const std::string &info = "")
      : xhcl::exception(
            domain, function,
            "batch error" + ((info.length() != 0) ? (": " + info) : "")) {}
};

class library_not_found : public xhcl::exception {
 public:
  library_not_found(const std::string &domain, const std::string &function,
                    const std::string &info = "")
      : xhcl::exception(domain, function,
                        "library not found" +
                            ((info.length() != 0) ? (": " + info) : "")) {}
};

}  // namespace xhcl

#endif  // _XHCL_EXCEPTIONS_HPP_
