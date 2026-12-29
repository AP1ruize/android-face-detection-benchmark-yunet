#include "pack.h"
#include "downsample.h"

#include <jni.h>
#include <opencv2/core.hpp>
#include <cstdint>
#include <limits>

namespace {
void invalid(JNIEnv* env, const char* message) {
    jclass type = env->FindClass("java/lang/IllegalArgumentException");
    if (type) env->ThrowNew(type, message);
}
}

extern "C" JNIEXPORT void JNICALL
Java_org_yunet_benchmark_NativePreprocessor_pack(JNIEnv* env, jclass, jlong address,
                                                  jobject output, jint width, jint height) {
    if (!address || !output || width <= 0 || height <= 0 || width > 4096 || height > 4096) {
        invalid(env, "Invalid Mat, buffer, or dimensions");
        return;
    }
    const auto* mat = reinterpret_cast<const cv::Mat*>(static_cast<std::uintptr_t>(address));
    const std::size_t pixels = static_cast<std::size_t>(width) * static_cast<std::size_t>(height);
    auto* dest = static_cast<float*>(env->GetDirectBufferAddress(output));
    const jlong capacity = env->GetDirectBufferCapacity(output);
    if (mat->type() != CV_8UC3 || mat->cols != width || mat->rows != height || !mat->isContinuous()
        || !mat->data || !dest || reinterpret_cast<std::uintptr_t>(dest) % alignof(float) != 0
        || capacity < 0 || static_cast<std::uint64_t>(capacity) < pixels * 3 * sizeof(float)) {
        invalid(env, "Expected contiguous CV_8UC3 Mat and aligned direct output buffer of sufficient capacity");
        return;
    }
    pack_bgr(mat->data, dest, pixels);
}

extern "C" JNIEXPORT void JNICALL
Java_org_yunet_benchmark_NativePreprocessor_downsample2x(JNIEnv* env, jclass, jlong address,
                                                         jobject output, jint width, jint height) {
    if (!address || !output || width <= 0 || height <= 0 || width > 4096 || height > 4096
        || width % 2 != 0 || height % 2 != 0) {
        invalid(env, "Expected positive even dimensions and valid Mat and buffer");
        return;
    }
    const auto* mat = reinterpret_cast<const cv::Mat*>(static_cast<std::uintptr_t>(address));
    const std::size_t pixels = static_cast<std::size_t>(width / 2) * static_cast<std::size_t>(height / 2);
    auto* dest = static_cast<float*>(env->GetDirectBufferAddress(output));
    const jlong capacity = env->GetDirectBufferCapacity(output);
    if (mat->type() != CV_8UC3 || mat->cols != width || mat->rows != height || !mat->isContinuous()
        || !mat->data || !dest || reinterpret_cast<std::uintptr_t>(dest) % alignof(float) != 0
        || capacity < 0 || static_cast<std::uint64_t>(capacity) < pixels * 3 * sizeof(float)) {
        invalid(env, "Expected contiguous CV_8UC3 Mat and aligned direct output buffer of sufficient capacity");
        return;
    }
    downsample2x_bgr(mat->data, dest, static_cast<std::size_t>(width), static_cast<std::size_t>(height));
}
