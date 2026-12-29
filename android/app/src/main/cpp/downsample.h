#pragma once
#include <cstddef>
#include <cstdint>
// Dimensions must be positive and even; output is planar BGR float at half size.
void downsample2x_bgr(const std::uint8_t* source, float* destination, std::size_t width, std::size_t height);
