#pragma once

#include <cstddef>
#include <cstdint>

// Convert interleaved BGR bytes to three contiguous B, G, R float planes.
// The caller supplies width * height * 3 input bytes and output floats.
void pack_bgr(const std::uint8_t* source, float* destination, std::size_t pixels);
