#include "pack.h"
#include <cassert>
#include <cstdint>
#include <vector>

int main() {
    // Includes zero pixels, a one-pixel image and an odd-length SIMD tail.
    for (std::size_t n : {std::size_t{0}, std::size_t{1}, std::size_t{7}, std::size_t{8}, std::size_t{17}, std::size_t{320 * 320}}) {
        std::vector<std::uint8_t> input(n * 3);
        for (std::size_t i = 0; i < input.size(); ++i) input[i] = static_cast<std::uint8_t>((i * 37 + 11) % 256);
        std::vector<float> output(n * 3 + 2, -1.0f);
        pack_bgr(input.data(), output.data() + 1, n);
        assert(output.front() == -1.0f && output.back() == -1.0f);
        for (std::size_t i = 0; i < n; ++i) {
            for (std::size_t c = 0; c < 3; ++c) assert(output[1 + c * n + i] == input[3 * i + c]);
        }
    }
}
