package org.yunet.benchmark;

import java.nio.ByteBuffer;

final class NativePreprocessor {
    static {
        System.loadLibrary("yunet_preprocess");
    }

    private NativePreprocessor() {}

    static native void pack(long matAddress, ByteBuffer destination, int width, int height);

    static native void downsample2x(long matAddress, ByteBuffer destination, int width, int height);
}
