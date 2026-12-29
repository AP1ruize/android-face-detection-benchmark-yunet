package org.yunet.benchmark;

import ai.onnxruntime.OrtException;
import java.util.List;
import org.opencv.core.Mat;

interface Detector extends AutoCloseable {
    Sample run(Mat image) throws OrtException;

    @Override
    void close() throws OrtException;

    final class Sample {
        final long preprocessNs;
        final long inferenceNs;
        final long postprocessNs;
        final List<float[]> boxes;

        Sample(long preprocessNs, long inferenceNs, long postprocessNs, List<float[]> boxes) {
            this.preprocessNs = preprocessNs;
            this.inferenceNs = inferenceNs;
            this.postprocessNs = postprocessNs;
            this.boxes = boxes;
        }
    }
}
