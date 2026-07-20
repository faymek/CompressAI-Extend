// Scalar dynamic-GMM rANS codec used only by the FlashGMM compatibility model.
//
// The public FlashGMM release modifies the global ``compressai.ans`` extension
// and selects its approximation and SIMD paths through environment variables.
// This private extension deliberately avoids both behaviours: the model passes
// an explicit approximation mode and this portable scalar implementation does
// not alter the coder used by any other CompressAI model.

#include <pybind11/numpy.h>
#include <pybind11/pybind11.h>

#include <algorithm>
#include <array>
#include <cassert>
#include <cmath>
#include <cstdint>
#include <cstring>
#include <stdexcept>
#include <string>
#include <utility>
#include <vector>

#include "rans64.h"

namespace py = pybind11;

namespace {

constexpr int kPrecision = 16;
constexpr uint32_t kMaxCdfValue = (1U << kPrecision) - 1;
constexpr uint32_t kBypassPrecision = 4;
constexpr uint32_t kMaxBypassValue = (1U << kBypassPrecision) - 1;
constexpr int kComponents = 4;
constexpr float kPi = 3.14159265358979323846F;
constexpr float kInvSqrtTwoPi = 0.3989422804014327F;

struct RansSymbol {
  uint16_t start;
  uint16_t range;
  bool bypass;
};

void validate_rows(const py::buffer_info& info, const char* name, py::ssize_t count) {
  if (info.ndim != 2 || info.shape[0] != count || info.shape[1] != kComponents) {
    throw std::runtime_error(std::string(name) + " must have shape (N, 4)");
  }
}

int validate_approximation(int approximation) {
  if (approximation < 0 || approximation > 2) {
    throw std::runtime_error("approximation must be 0 (polya), 1 (a-and-s), or 2 (logistic)");
  }
  return approximation;
}

float normal_cdf(float x, int approximation) {
  switch (approximation) {
    case 0: {
      const float squared = x * x;
      const float inside = std::max(0.0F, 1.0F - std::exp(-2.0F * squared / kPi));
      const float root = std::sqrt(inside);
      return 0.5F * (1.0F + std::copysign(root, x));
    }
    case 1: {
      constexpr float p = 0.2316419F;
      constexpr float b1 = 0.319381530F;
      constexpr float b2 = -0.356563782F;
      constexpr float b3 = 1.781477937F;
      constexpr float b4 = -1.821255978F;
      constexpr float b5 = 1.330274429F;
      const float abs_x = std::abs(x);
      const float density = kInvSqrtTwoPi * std::exp(-0.5F * x * x);
      const float t = 1.0F / (1.0F + p * abs_x);
      const float polynomial = t * (b1 + t * (b2 + t * (b3 + t * (b4 + t * b5))));
      const float positive = 1.0F - density * polynomial;
      return x >= 0.0F ? positive : 1.0F - positive;
    }
    case 2:
      return 1.0F / (1.0F + std::exp(-1.702F * x));
    default:
      throw std::logic_error("validated approximation is unreachable");
  }
}

std::pair<uint16_t, uint16_t> gmm_interval(
    int32_t value,
    const float* scales,
    const float* means,
    const float* weights,
    int approximation) {
  const float lower = static_cast<float>(value) - 0.5F;
  const float upper = lower + 1.0F;
  float cdf_lower = 0.0F;
  float cdf_upper = 0.0F;
  for (int component = 0; component < kComponents; ++component) {
    cdf_lower += weights[component]
        * normal_cdf((lower - means[component]) / scales[component], approximation);
    cdf_upper += weights[component]
        * normal_cdf((upper - means[component]) / scales[component], approximation);
  }
  cdf_lower = std::clamp(cdf_lower, 0.0F, 1.0F);
  cdf_upper = std::clamp(cdf_upper, 0.0F, 1.0F);
  return {
      static_cast<uint16_t>(cdf_lower * static_cast<float>(kMaxCdfValue)),
      static_cast<uint16_t>(cdf_upper * static_cast<float>(kMaxCdfValue)),
  };
}

void rans_put_bits(Rans64State* state, uint32_t** output, uint32_t value, uint32_t bits) {
  assert(bits <= 16);
  assert(value < (1U << bits));
  uint64_t current = *state;
  const uint32_t frequency = 1U << (kPrecision - bits);
  const uint64_t maximum = ((RANS64_L >> kPrecision) << 32) * frequency;
  if (current >= maximum) {
    *output -= 1;
    **output = static_cast<uint32_t>(current);
    current >>= 32;
  }
  *state = (current << bits) | value;
}

uint32_t rans_get_bits(Rans64State* state, uint32_t** input, uint32_t bits) {
  uint64_t current = *state;
  const uint32_t value = current & ((1U << bits) - 1);
  current >>= bits;
  if (current < RANS64_L) {
    current = (current << 32) | **input;
    *input += 1;
  }
  *state = current;
  return value;
}

uint32_t to_raw_bits(int32_t value) {
  uint32_t raw = 0;
  static_assert(sizeof(raw) == sizeof(value));
  std::memcpy(&raw, &value, sizeof(raw));
  return raw;
}

int32_t from_raw_bits(uint32_t raw) {
  int32_t value = 0;
  static_assert(sizeof(raw) == sizeof(value));
  std::memcpy(&value, &raw, sizeof(value));
  return value;
}

void append_bypass(std::vector<RansSymbol>* symbols, int32_t value) {
  const uint32_t raw = to_raw_bits(value);
  uint32_t remaining = raw;
  uint32_t count = 0;
  while (remaining != 0 && count * kBypassPrecision < 32) {
    remaining >>= kBypassPrecision;
    ++count;
  }
  while (count >= kMaxBypassValue) {
    symbols->push_back({static_cast<uint16_t>(kMaxBypassValue),
                        static_cast<uint16_t>(kMaxBypassValue + 1), true});
    count -= kMaxBypassValue;
  }
  symbols->push_back(
      {static_cast<uint16_t>(count), static_cast<uint16_t>(count + 1), true});
  for (uint32_t part = 0; part < count; ++part) {
    const uint32_t bits = (raw >> (part * kBypassPrecision)) & kMaxBypassValue;
    symbols->push_back(
        {static_cast<uint16_t>(bits), static_cast<uint16_t>(bits + 1), true});
  }
}

int32_t decode_bypass(Rans64State* state, uint32_t** input) {
  uint32_t count_part = rans_get_bits(state, input, kBypassPrecision);
  uint32_t count = count_part;
  while (count_part == kMaxBypassValue) {
    count_part = rans_get_bits(state, input, kBypassPrecision);
    count += count_part;
  }
  if (count > 8) {
    throw std::runtime_error("invalid FlashGMM bypass length");
  }
  uint32_t raw = 0;
  for (uint32_t part = 0; part < count; ++part) {
    raw |= rans_get_bits(state, input, kBypassPrecision) << (part * kBypassPrecision);
  }
  return from_raw_bits(raw);
}

py::bytes encode(
    py::array_t<int32_t, py::array::c_style | py::array::forcecast> symbols,
    py::array_t<float, py::array::c_style | py::array::forcecast> scales,
    py::array_t<float, py::array::c_style | py::array::forcecast> means,
    py::array_t<float, py::array::c_style | py::array::forcecast> weights,
    int approximation) {
  approximation = validate_approximation(approximation);
  const auto symbols_info = symbols.request();
  const auto scales_info = scales.request();
  const auto means_info = means.request();
  const auto weights_info = weights.request();
  if (symbols_info.ndim != 1) {
    throw std::runtime_error("symbols must be one-dimensional");
  }
  const py::ssize_t count = symbols_info.shape[0];
  validate_rows(scales_info, "scales", count);
  validate_rows(means_info, "means", count);
  validate_rows(weights_info, "weights", count);

  const auto* symbol_values = static_cast<const int32_t*>(symbols_info.ptr);
  const auto* scale_values = static_cast<const float*>(scales_info.ptr);
  const auto* mean_values = static_cast<const float*>(means_info.ptr);
  const auto* weight_values = static_cast<const float*>(weights_info.ptr);
  std::vector<RansSymbol> queued;
  queued.reserve(static_cast<size_t>(count) * 2);

  for (py::ssize_t index = 0; index < count; ++index) {
    const auto [start, end] = gmm_interval(
        symbol_values[index], scale_values + index * kComponents,
        mean_values + index * kComponents, weight_values + index * kComponents,
        approximation);
    const uint16_t range = static_cast<uint16_t>(end - start);
    if (range == 0) {
      queued.push_back({static_cast<uint16_t>(kMaxCdfValue), 1, false});
      append_bypass(&queued, symbol_values[index]);
    } else {
      queued.push_back({start, range, false});
    }
  }

  Rans64State state;
  Rans64EncInit(&state);
  std::vector<uint32_t> output(queued.size() + 16, 0xCCCCCCCCU);
  uint32_t* output_ptr = output.data() + output.size();
  for (auto item = queued.rbegin(); item != queued.rend(); ++item) {
    if (item->bypass) {
      rans_put_bits(&state, &output_ptr, item->start, kBypassPrecision);
    } else {
      Rans64EncPut(&state, &output_ptr, item->start, item->range, kPrecision);
    }
  }
  Rans64EncFlush(&state, &output_ptr);
  const size_t bytes = static_cast<size_t>(
      std::distance(output_ptr, output.data() + output.size()) * sizeof(uint32_t));
  return py::bytes(reinterpret_cast<const char*>(output_ptr), bytes);
}

py::array_t<int32_t> decode(
    py::bytes bitstream,
    py::array_t<float, py::array::c_style | py::array::forcecast> scales,
    py::array_t<float, py::array::c_style | py::array::forcecast> means,
    py::array_t<float, py::array::c_style | py::array::forcecast> weights,
    int maximum_abs_value,
    int approximation) {
  approximation = validate_approximation(approximation);
  if (maximum_abs_value < 1) {
    throw std::runtime_error("maximum_abs_value must be positive");
  }
  const auto scales_info = scales.request();
  const auto means_info = means.request();
  const auto weights_info = weights.request();
  if (scales_info.ndim != 2 || scales_info.shape[1] != kComponents) {
    throw std::runtime_error("scales must have shape (N, 4)");
  }
  const py::ssize_t count = scales_info.shape[0];
  validate_rows(means_info, "means", count);
  validate_rows(weights_info, "weights", count);

  const std::string encoded = bitstream;
  if (encoded.size() < 8 || encoded.size() % sizeof(uint32_t) != 0) {
    throw std::runtime_error("invalid FlashGMM rANS stream");
  }
  std::vector<uint32_t> storage(encoded.size() / sizeof(uint32_t));
  std::memcpy(storage.data(), encoded.data(), encoded.size());
  uint32_t* input = storage.data();
  Rans64State state;
  Rans64DecInit(&state, &input);

  const auto* scale_values = static_cast<const float*>(scales_info.ptr);
  const auto* mean_values = static_cast<const float*>(means_info.ptr);
  const auto* weight_values = static_cast<const float*>(weights_info.ptr);
  py::array_t<int32_t> result(count);
  auto output = result.mutable_unchecked<1>();

  for (py::ssize_t index = 0; index < count; ++index) {
    const uint32_t cumulative = Rans64DecGet(&state, kPrecision);
    if (cumulative == kMaxCdfValue) {
      Rans64DecAdvance(&state, &input, kMaxCdfValue, 1, kPrecision);
      output(index) = decode_bypass(&state, &input);
      continue;
    }

    int32_t lower = -maximum_abs_value;
    int32_t upper = maximum_abs_value;
    int32_t value = 0;
    uint16_t start = 0;
    uint16_t end = 0;
    bool found = false;
    while (lower <= upper) {
      value = lower + (upper - lower) / 2;
      std::tie(start, end) = gmm_interval(
          value, scale_values + index * kComponents,
          mean_values + index * kComponents, weight_values + index * kComponents,
          approximation);
      if (start <= cumulative && end > cumulative) {
        found = true;
        break;
      }
      if (start > cumulative) {
        upper = value - 1;
      } else {
        lower = value + 1;
      }
    }
    if (!found) {
      throw std::runtime_error("FlashGMM dynamic CDF did not bracket rANS value");
    }
    const uint16_t range = static_cast<uint16_t>(end - start);
    if (range == 0) {
      throw std::runtime_error("FlashGMM decoder selected zero-probability interval");
    }
    Rans64DecAdvance(&state, &input, start, range, kPrecision);
    output(index) = value;
  }
  return result;
}

}  // namespace

PYBIND11_MODULE(_flashgmm, module) {
  module.doc() = "Model-local scalar dynamic-GMM rANS codec for FlashGMM.";
  module.def("encode", &encode, py::arg("symbols"), py::arg("scales"),
             py::arg("means"), py::arg("weights"), py::arg("approximation") = 0);
  module.def("decode", &decode, py::arg("bitstream"), py::arg("scales"),
             py::arg("means"), py::arg("weights"), py::arg("maximum_abs_value"),
             py::arg("approximation") = 0);
}
