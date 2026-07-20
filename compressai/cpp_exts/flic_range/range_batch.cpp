// Batch range encode/decode for FLIC's per-symbol CDF rows.

#include <pybind11/numpy.h>
#include <pybind11/pybind11.h>

#include <cstdint>
#include <sstream>
#include <stdexcept>
#include <string>

#include "range_coder_impl.h"

namespace py = pybind11;

namespace {

void check_cdf_row(const int32_t* begin, const int32_t* end) {
  if (end - begin < 2) {
    throw std::runtime_error("cdf row must have length >= 2");
  }
}

}  // namespace

py::bytes encode_sequence(
    py::array_t<int32_t, py::array::c_style | py::array::forcecast> symbols,
    py::array_t<int32_t, py::array::c_style | py::array::forcecast> cdf,
    int precision) {
  auto symbols_info = symbols.request();
  auto cdf_info = cdf.request();
  if (symbols_info.ndim != 1) {
    throw std::runtime_error("symbols must be one-dimensional");
  }
  if (cdf_info.ndim != 2) {
    throw std::runtime_error("cdf must be two-dimensional (N, L)");
  }
  const py::ssize_t count = symbols_info.shape[0];
  if (cdf_info.shape[0] != count) {
    throw std::runtime_error("symbols and CDF rows must have equal length");
  }
  const int cdf_length = static_cast<int>(cdf_info.shape[1]);
  const auto* symbols_ptr = static_cast<const int32_t*>(symbols_info.ptr);
  const auto* cdf_ptr = static_cast<const int32_t*>(cdf_info.ptr);

  std::ostringstream stream;
  RangeEncoderImpl encoder;
  for (py::ssize_t index = 0; index < count; ++index) {
    const int32_t* row = cdf_ptr + index * cdf_length;
    check_cdf_row(row, row + cdf_length);
    const int32_t symbol = symbols_ptr[index];
    if (symbol < 0 || symbol + 1 >= cdf_length) {
      throw std::runtime_error("symbol index is outside its CDF row");
    }
    encoder.encode(row[symbol], row[symbol + 1], precision, stream);
  }
  encoder.finalize(stream);
  return py::bytes(stream.str());
}

class DecoderSession {
 public:
  explicit DecoderSession(py::bytes bitstream) : data_(bitstream), stream_(data_) {}

  py::array_t<int32_t> decode_many(
      py::array_t<int32_t, py::array::c_style | py::array::forcecast> cdf,
      int precision) {
    auto cdf_info = cdf.request();
    if (cdf_info.ndim != 2) {
      throw std::runtime_error("cdf must be two-dimensional (N, L)");
    }
    const py::ssize_t count = cdf_info.shape[0];
    const int cdf_length = static_cast<int>(cdf_info.shape[1]);
    const auto* cdf_ptr = static_cast<const int32_t*>(cdf_info.ptr);
    py::array_t<int32_t> outputs(count);
    auto values = outputs.mutable_unchecked<1>();
    for (py::ssize_t index = 0; index < count; ++index) {
      const int32_t* row = cdf_ptr + index * cdf_length;
      check_cdf_row(row, row + cdf_length);
      values(index) = decoder_.decode(stream_, row, row + cdf_length, precision);
    }
    return outputs;
  }

 private:
  std::string data_;
  std::istringstream stream_;
  RangeDecoderImpl decoder_;
};

PYBIND11_MODULE(_flic_range, module) {
  module.def("encode_sequence", &encode_sequence, py::arg("symbols"),
             py::arg("cdf"), py::arg("precision") = 16);
  py::class_<DecoderSession>(module, "DecoderSession")
      .def(py::init<py::bytes>())
      .def("decode_many", &DecoderSession::decode_many, py::arg("cdf"),
           py::arg("precision") = 16);
}
