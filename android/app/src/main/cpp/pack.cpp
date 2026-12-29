#include "pack.h"

#if defined(__aarch64__)
#include <arm_neon.h>

namespace {
void store_eight(float* destination, uint8x8_t bytes) {
    const uint16x8_t words = vmovl_u8(bytes);
    vst1q_f32(destination, vcvtq_f32_u32(vmovl_u16(vget_low_u16(words))));
    vst1q_f32(destination + 4, vcvtq_f32_u32(vmovl_u16(vget_high_u16(words))));
}
}
#endif

void pack_bgr(const std::uint8_t* source, float* destination, std::size_t pixels) {
    std::size_t i = 0;
#if defined(__aarch64__)
    for (; pixels - i >= 8; i += 8) {
        const uint8x8x3_t channels = vld3_u8(source + i * 3);
        store_eight(destination + i, channels.val[0]);
        store_eight(destination + pixels + i, channels.val[1]);
        store_eight(destination + 2 * pixels + i, channels.val[2]);
    }
#endif
    for (; i < pixels; ++i) {
        destination[i] = source[i * 3];
        destination[pixels + i] = source[i * 3 + 1];
        destination[2 * pixels + i] = source[i * 3 + 2];
    }
}
