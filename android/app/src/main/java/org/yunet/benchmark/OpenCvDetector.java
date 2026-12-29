package org.yunet.benchmark;

import static org.yunet.benchmark.YuNetDecoder.SIZE;

import java.io.File;
import java.util.ArrayList;
import java.util.List;
import org.opencv.core.Mat;
import org.opencv.core.Size;
import org.opencv.imgproc.Imgproc;
import org.opencv.objdetect.FaceDetectorYN;

final class OpenCvDetector implements Detector {
    private final Size target = new Size(SIZE, SIZE);
    private final FaceDetectorYN detector;
    private final Mat resized = new Mat();
    private final Mat faces = new Mat();
    private final float[] row = new float[15];

    OpenCvDetector(File model) {
        detector = FaceDetectorYN.create(model.getAbsolutePath(), "", target,
                YuNetDecoder.SCORE_THRESHOLD, YuNetDecoder.NMS_THRESHOLD, 5000);
    }

    @Override
    public Sample run(Mat image) {
        long start = System.nanoTime();
        Imgproc.resize(image, resized, target, 0, 0, Imgproc.INTER_LINEAR);
        long prepared = System.nanoTime();
        detector.detect(resized, faces);
        long inferred = System.nanoTime();

        float scaleX = (float) image.cols() / SIZE;
        float scaleY = (float) image.rows() / SIZE;
        List<float[]> boxes = new ArrayList<>(faces.rows());
        for (int index = 0; index < faces.rows(); index++) {
            faces.get(index, 0, row);
            boxes.add(new float[] {row[0] * scaleX, row[1] * scaleY,
                    row[2] * scaleX, row[3] * scaleY, row[14]});
        }
        return new Sample(prepared - start, inferred - prepared, System.nanoTime() - inferred, boxes);
    }

    @Override
    public void close() {
        faces.release();
        resized.release();
    }
}
