#include "downsample.h"
#if defined(__aarch64__)
#include <arm_neon.h>
namespace {
void store_eight(float* destination, uint8x8_t bytes) {
    const uint16x8_t words = vmovl_u8(bytes);
    vst1q_f32(destination, vcvtq_f32_u32(vmovl_u16(vget_low_u16(words))));
    vst1q_f32(destination + 4, vcvtq_f32_u32(vmovl_u16(vget_high_u16(words))));
}
uint8x8_t average(uint8x16_t top, uint8x16_t bottom) {
    return vrshrn_n_u16(vaddq_u16(vpaddlq_u8(top), vpaddlq_u8(bottom)), 2);
}
}
#endif
void downsample2x_bgr(const std::uint8_t* source, float* destination, std::size_t width, std::size_t height) {
    const std::size_t out_width = width / 2, out_height = height / 2;
    const std::size_t plane = out_width * out_height;
    for (std::size_t y = 0; y < out_height; ++y) {
        const auto* top = source + 2 * y * width * 3;
        const auto* bottom = top + width * 3;
        std::size_t x = 0;
#if defined(__aarch64__)
        for (; out_width - x >= 8; x += 8) {
            const uint8x16x3_t a = vld3q_u8(top + x * 6);
            const uint8x16x3_t b = vld3q_u8(bottom + x * 6);
            for (std::size_t c = 0; c < 3; ++c)
                store_eight(destination + c * plane + y * out_width + x, average(a.val[c], b.val[c]));
        }
#endif
        for (; x < out_width; ++x) {
            for (std::size_t c = 0; c < 3; ++c) {
                const std::size_t j = 6 * x + c;
                destination[c * plane + y * out_width + x] =
                    (top[j] + top[j + 3] + bottom[j] + bottom[j + 3] + 2) >> 2;
            }
        }
    }
}
