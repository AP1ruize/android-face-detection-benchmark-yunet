package org.yunet.benchmark;

import static org.yunet.benchmark.YuNetDecoder.SIZE;

import ai.onnxruntime.OnnxTensor;
import ai.onnxruntime.OrtEnvironment;
import ai.onnxruntime.OrtException;
import ai.onnxruntime.OrtSession;
import java.io.File;
import java.nio.ByteBuffer;
import java.nio.ByteOrder;
import java.nio.FloatBuffer;
import java.security.MessageDigest;
import java.security.NoSuchAlgorithmException;
import java.util.Collections;
import java.util.LinkedHashMap;
import java.util.List;
import java.util.Map;
import org.opencv.core.Mat;
import org.opencv.core.Size;
import org.opencv.imgproc.Imgproc;

final class YuNetDetector implements Detector {
    private static final int PIXELS = SIZE * SIZE;
    private static final Size TARGET = new Size(SIZE, SIZE);
    private final ByteBuffer storage = directBuffer(3 * PIXELS);
    private final FloatBuffer inputData = storage.asFloatBuffer();
    private final Mat resized = new Mat();
    private final Map<String, OnnxTensor> outputs = new LinkedHashMap<>();
    private final Map<String, FloatBuffer> outputData = new LinkedHashMap<>();
    private final byte[] interleaved;
    private final boolean downsample2x;
    private final OrtSession session;
    private OnnxTensor input;
    private Map<String, OnnxTensor> inputs;

    YuNetDetector(File model, String mode) throws OrtException {
        interleaved = mode.startsWith("java") ? new byte[3 * PIXELS] : null;
        downsample2x = mode.endsWith("2x");
        OrtEnvironment env = OrtEnvironment.getEnvironment();
        try (OrtSession.SessionOptions options = new OrtSession.SessionOptions()) {
            options.setIntraOpNumThreads(1);
            options.setInterOpNumThreads(1);
            options.setExecutionMode(OrtSession.SessionOptions.ExecutionMode.SEQUENTIAL);
            options.setOptimizationLevel(OrtSession.SessionOptions.OptLevel.ALL_OPT);
            session = env.createSession(model.getAbsolutePath(), options);
        }
        try {
            if (session.getNumInputs() != 1) {
                throw new IllegalArgumentException("Expected one YuNet input");
            }
            input = OnnxTensor.createTensor(env, inputData, new long[] {1, 3, SIZE, SIZE});
            inputs = Collections.singletonMap(session.getInputNames().iterator().next(), input);
            for (int stride : YuNetDecoder.STRIDES) {
                int cells = (SIZE / stride) * (SIZE / stride);
                bind(env, "cls_" + stride, cells, 1);
                bind(env, "obj_" + stride, cells, 1);
                bind(env, "bbox_" + stride, cells, 4);
                bind(env, "kps_" + stride, cells, 10);
            }
            if (!outputs.keySet().equals(session.getOutputNames())) {
                throw new IllegalArgumentException("Unexpected YuNet output names");
            }
        } catch (OrtException | RuntimeException failure) {
            try {
                close();
            } catch (OrtException cleanupError) {
                failure.addSuppressed(cleanupError);
            }
            throw failure;
        }
    }

    private static ByteBuffer directBuffer(int count) {
        return ByteBuffer.allocateDirect(count * Float.BYTES).order(ByteOrder.nativeOrder());
    }

    private void bind(OrtEnvironment env, String name, int cells, int fields) throws OrtException {
        FloatBuffer data = directBuffer(cells * fields).asFloatBuffer();
        outputData.put(name, data);
        outputs.put(name, OnnxTensor.createTensor(env, data, new long[] {1, cells, fields}));
    }

    private void preprocess(Mat image) {
        if (downsample2x && interleaved == null) {
            NativePreprocessor.downsample2x(image.getNativeObjAddr(), storage, image.cols(), image.rows());
            return;
        }
        int interpolation = downsample2x ? Imgproc.INTER_AREA : Imgproc.INTER_LINEAR;
        Imgproc.resize(image, resized, TARGET, 0, 0, interpolation);
        if (interleaved == null) {
            NativePreprocessor.pack(resized.getNativeObjAddr(), storage, SIZE, SIZE);
            return;
        }
        if (resized.get(0, 0, interleaved) != interleaved.length) {
            throw new IllegalStateException("Incomplete BGR frame");
        }
        for (int pixel = 0; pixel < PIXELS; pixel++) {
            int offset = pixel * 3;
            inputData.put(pixel, interleaved[offset] & 255);
            inputData.put(pixel + PIXELS, interleaved[offset + 1] & 255);
            inputData.put(pixel + 2 * PIXELS, interleaved[offset + 2] & 255);
        }
    }

    @Override
    public Sample run(Mat image) throws OrtException {
        long start = System.nanoTime();
        preprocess(image);
        long prepared = System.nanoTime();
        try (OrtSession.Result ignored = session.run(inputs, outputs)) {
            // ORT writes into the same direct buffers throughout the run.
        }
        long inferred = System.nanoTime();
        List<float[]> boxes = YuNetDecoder.decode(outputData, image.cols(), image.rows());
        long end = System.nanoTime();
        return new Sample(prepared - start, inferred - prepared, end - inferred, boxes);
    }

    String inputTensorSha256() throws NoSuchAlgorithmException {
        MessageDigest digest = MessageDigest.getInstance("SHA-256");
        ByteBuffer bytes = storage.asReadOnlyBuffer();
        bytes.clear();
        digest.update(bytes);
        StringBuilder hex = new StringBuilder(64);
        for (byte value : digest.digest()) {
            hex.append(Character.forDigit((value & 0xff) >>> 4, 16));
            hex.append(Character.forDigit(value & 0x0f, 16));
        }
        return hex.toString();
    }

    @Override
    public void close() throws OrtException {
        resized.release();
        for (OnnxTensor output : outputs.values()) {
            output.close();
        }
        if (input != null) {
            input.close();
        }
        session.close();
    }
}
