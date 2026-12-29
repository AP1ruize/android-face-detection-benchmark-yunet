#include "downsample.h"
#include <cassert>
#include <cstdint>
#include <vector>
int main() {
    for (std::size_t width : {std::size_t{2}, std::size_t{14}, std::size_t{16}, std::size_t{18}, std::size_t{640}}) {
        const std::size_t height = 6, plane = width * height / 4;
        std::vector<std::uint8_t> input(width * height * 3);
        for (std::size_t i = 0; i < input.size(); ++i) input[i] = static_cast<std::uint8_t>((i * 37 + i / 11) % 256);
        std::vector<float> output(3 * plane + 2, -1.0f);
        downsample2x_bgr(input.data(), output.data() + 1, width, height);
        assert(output.front() == -1.0f && output.back() == -1.0f);
        for (std::size_t y = 0; y < height / 2; ++y) for (std::size_t x = 0; x < width / 2; ++x)
            for (std::size_t c = 0; c < 3; ++c) {
                const std::size_t i = (2 * y * width + 2 * x) * 3 + c;
                const int expected = (input[i] + input[i + 3] + input[i + width * 3] + input[i + width * 3 + 3] + 2) >> 2;
                assert(output[1 + c * plane + y * (width / 2) + x] == expected);
            }
    }
}
