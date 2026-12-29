package org.yunet.benchmark;

import java.nio.FloatBuffer;
import java.util.ArrayList;
import java.util.Comparator;
import java.util.List;
import java.util.Map;

final class YuNetDecoder {
    static final int SIZE = 320;
    static final int[] STRIDES = {8, 16, 32};
    static final float SCORE_THRESHOLD = 0.9f;
    static final float NMS_THRESHOLD = 0.3f;

    private YuNetDecoder() {}

    static List<float[]> decode(Map<String, FloatBuffer> outputs, int width, int height) {
        List<float[]> candidates = new ArrayList<>();
        for (int stride : STRIDES) {
            FloatBuffer classes = outputs.get("cls_" + stride);
            FloatBuffer objects = outputs.get("obj_" + stride);
            FloatBuffer boxes = outputs.get("bbox_" + stride);
            int side = SIZE / stride;
            for (int cell = 0; cell < side * side; cell++) {
                float score = (float) Math.sqrt(clamp(classes.get(cell)) * clamp(objects.get(cell)));
                if (!(score > SCORE_THRESHOLD)) {
                    continue;
                }
                int offset = 4 * cell;
                float w = (float) Math.exp(boxes.get(offset + 2)) * stride;
                float h = (float) Math.exp(boxes.get(offset + 3)) * stride;
                float x = (cell % side + boxes.get(offset)) * stride - w / 2;
                float y = (cell / side + boxes.get(offset + 1)) * stride - h / 2;
                if (!Float.isFinite(x) || !Float.isFinite(y) || !Float.isFinite(w)
                        || !Float.isFinite(h) || w <= 0 || h <= 0) {
                    throw new IllegalStateException("Invalid YuNet box");
                }
                candidates.add(new float[] {x, y, w, h, score});
            }
        }

        candidates.sort(Comparator.comparingDouble(box -> -box[4]));
        List<float[]> selected = new ArrayList<>();
        for (float[] candidate : candidates) {
            boolean suppressed = false;
            for (float[] previous : selected) {
                if (iou(previous, candidate) > NMS_THRESHOLD) {
                    suppressed = true;
                    break;
                }
            }
            if (!suppressed) {
                selected.add(candidate);
            }
        }
        float scaleX = (float) width / SIZE;
        float scaleY = (float) height / SIZE;
        for (float[] box : selected) {
            box[0] *= scaleX;
            box[1] *= scaleY;
            box[2] *= scaleX;
            box[3] *= scaleY;
        }
        return selected;
    }

    private static float clamp(float value) {
        return Math.min(1, Math.max(0, value));
    }

    private static float iou(float[] a, float[] b) {
        float left = Math.max(a[0], b[0]);
        float top = Math.max(a[1], b[1]);
        float right = Math.min(a[0] + a[2], b[0] + b[2]);
        float bottom = Math.min(a[1] + a[3], b[1] + b[3]);
        float overlap = Math.max(0, right - left) * Math.max(0, bottom - top);
        return overlap / (a[2] * a[3] + b[2] * b[3] - overlap);
    }
}
