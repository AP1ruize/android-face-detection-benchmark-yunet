#include "pack.h"

void pack_bgr(const std::uint8_t* source, float* destination, std::size_t pixels) {
    for (std::size_t i = 0; i < pixels; ++i) {
        destination[i] = source[i * 3];
        destination[pixels + i] = source[i * 3 + 1];
        destination[2 * pixels + i] = source[i * 3 + 2];
    }
}
