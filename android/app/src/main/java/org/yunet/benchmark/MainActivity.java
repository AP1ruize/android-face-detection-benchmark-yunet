package org.yunet.benchmark;

import android.app.Activity;
import android.content.Intent;
import android.graphics.BitmapFactory;
import android.os.Bundle;
import android.os.Debug;
import android.util.AtomicFile;
import android.util.Log;
import android.widget.TextView;
import ai.onnxruntime.OrtEnvironment;
import java.io.File;
import java.io.FileOutputStream;
import java.io.IOException;
import java.io.InputStream;
import java.nio.charset.StandardCharsets;
import java.security.MessageDigest;
import java.util.ArrayList;
import java.util.List;
import java.util.concurrent.atomic.AtomicBoolean;
import org.json.JSONArray;
import org.json.JSONException;
import org.json.JSONObject;
import org.opencv.core.Core;
import org.opencv.core.CvType;
import org.opencv.core.Mat;
import org.opencv.imgcodecs.Imgcodecs;

public final class MainActivity extends Activity {
    private static final String TAG = "YuNetBenchmark";
    private static final AtomicBoolean RUNNING = new AtomicBoolean();
    private TextView status;

    @Override
    protected void onCreate(Bundle savedInstanceState) {
        super.onCreate(savedInstanceState);
        status = new TextView(this);
        setContentView(status);
        startRun(getIntent());
    }

    @Override
    protected void onNewIntent(Intent intent) {
        super.onNewIntent(intent);
        setIntent(intent);
        startRun(intent);
    }

    private void startRun(Intent intent) {
        String runId = extra(intent, "run_id", "");
        if (BuildConfig.LOCAL_SMOKE && !runId.matches("[a-f0-9]{32}")) {
            status.setText("Launch this local benchmark using tools/run_release.py");
            return;
        }
        if (!RUNNING.compareAndSet(false, true)) {
            status.setText("Benchmark already running");
            return;
        }
        status.setText("Running YuNet benchmark");
        new Thread(() -> {
            try {
                File directory = BuildConfig.LOCAL_SMOKE ? getExternalFilesDir(null) : getFilesDir();
                if (directory == null) {
                    throw new IOException("Benchmark output directory unavailable");
                }
                AtomicFile result = new AtomicFile(new File(directory, "result.json"));
                result.delete();
                String mode = extra(intent, "mode", "java");
                JSONObject report;
                try {
                    JSONObject inputs = null;
                    if (BuildConfig.LOCAL_SMOKE) {
                        inputs = new JSONObject()
                                .put("input_sha256", copyAsset("input.jpg"))
                                .put("model_sha256", copyAsset("yunet.onnx"))
                                .put("input_kind", "file");
                    }
                    report = benchmark(intent, mode);
                    if (inputs != null) {
                        report.put("host_input", inputs);
                    }
                } catch (Exception | LinkageError error) {
                    Log.e(TAG, "Benchmark failed", error);
                    report = new JSONObject().put("status", "error").put("mode", mode)
                            .put("error", error.toString());
                }
                if (BuildConfig.LOCAL_SMOKE) {
                    report.put("run_id", runId);
                }
                write(result, report);
                String message = report.optString("error", "Complete. Saved result.json");
                runOnUiThread(() -> status.setText(message));
            } catch (IOException | JSONException error) {
                Log.e(TAG, "Cannot publish result", error);
                runOnUiThread(() -> status.setText(error.toString()));
            } finally {
                RUNNING.set(false);
            }
        }, "yunet-benchmark").start();
    }

    private static String extra(Intent intent, String key, String fallback) {
        String value = intent.getStringExtra(key);
        return value == null ? fallback : value;
    }

    private String copyAsset(String name) throws Exception {
        MessageDigest digest = MessageDigest.getInstance("SHA-256");
        try (InputStream source = getAssets().open(name);
                FileOutputStream target = new FileOutputStream(new File(getFilesDir(), name))) {
            byte[] buffer = new byte[8192];
            int count;
            while ((count = source.read(buffer)) != -1) {
                target.write(buffer, 0, count);
                digest.update(buffer, 0, count);
            }
        }
        StringBuilder hex = new StringBuilder();
        for (byte value : digest.digest()) {
            hex.append(Character.forDigit((value >> 4) & 15, 16));
            hex.append(Character.forDigit(value & 15, 16));
        }
        return hex.toString();
    }

    private File inputFile(String name) {
        if (!name.matches("[a-zA-Z0-9][a-zA-Z0-9_.-]{0,127}")) {
            throw new IllegalArgumentException("Expected a file name in filesDir");
        }
        File file = new File(getFilesDir(), name);
        if (!file.isFile() || file.length() == 0 || file.length() > 32 * 1024 * 1024) {
            throw new IllegalArgumentException("Missing, empty or oversized file: " + name);
        }
        return file;
    }

    private Mat loadImage(String name) {
        if (name.equals("synthetic")) {
            int side = 640;
            byte[] pixels = new byte[side * side * 3];
            for (int y = 0; y < side; y++) {
                for (int x = 0; x < side; x++) {
                    int offset = (y * side + x) * 3;
                    pixels[offset] = (byte) x;
                    pixels[offset + 1] = (byte) y;
                    pixels[offset + 2] = (byte) (x ^ y);
                }
            }
            Mat image = new Mat(side, side, CvType.CV_8UC3);
            image.put(0, 0, pixels);
            return image;
        }
        String path = inputFile(name).getAbsolutePath();
        BitmapFactory.Options bounds = new BitmapFactory.Options();
        bounds.inJustDecodeBounds = true;
        BitmapFactory.decodeFile(path, bounds);
        if (bounds.outWidth <= 0 || bounds.outHeight <= 0
                || (long) bounds.outWidth * bounds.outHeight > 16_000_000
                || !("image/png".equals(bounds.outMimeType)
                        || "image/jpeg".equals(bounds.outMimeType))) {
            throw new IllegalArgumentException("Expected a PNG or JPEG up to 16 megapixels");
        }
        Mat image = Imgcodecs.imread(path, Imgcodecs.IMREAD_COLOR);
        if (image.empty()) {
            image.release();
            throw new IllegalArgumentException("Cannot decode image");
        }
        return image;
    }

    private JSONObject benchmark(Intent intent, String mode) throws Exception {
        int warmup = intent.getIntExtra("warmup", 5);
        int rounds = intent.getIntExtra("rounds", 20);
        if (warmup < 0 || warmup > 100 || rounds < 1 || rounds > 1000) {
            throw new IllegalArgumentException("Expected warmup 0–100 and rounds 1–1000");
        }
        if (!mode.equals("java") && !mode.equals("native")
                && !mode.equals("java2x") && !mode.equals("native2x")
                && !mode.equals("cv") && !mode.equals("control")) {
            throw new IllegalArgumentException("Unknown mode: " + mode);
        }
        if (mode.startsWith("native") && !BuildConfig.WITH_NATIVE) {
            throw new IllegalArgumentException("Build with -PwithNative=true for native mode");
        }
        String inputName = BuildConfig.LOCAL_SMOKE ? "input.jpg" : extra(intent, "input", "synthetic");
        String modelName = BuildConfig.LOCAL_SMOKE ? "yunet.onnx" : extra(intent, "model", "yunet.onnx");
        System.loadLibrary("opencv_java4");
        Core.setNumThreads(1);
        OrtEnvironment.getEnvironment();
        Mat image = loadImage(inputName);
        try {
            if (mode.endsWith("2x") && (image.cols() != 640 || image.rows() != 640)) {
                throw new IllegalArgumentException("2× modes require a 640×640 image");
            }
            boolean control = mode.equals("control");
            List<Detector.Sample> samples = new ArrayList<>(rounds);
            File model = control ? null : inputFile(modelName);
            JSONObject memory = new JSONObject().put("baseline", memorySnapshot());
            long start = System.nanoTime();
            long loadNs;
            String inputTensorSha256 = null;
            try (Detector detector = control ? null : createDetector(model, mode)) {
                loadNs = control ? 0 : System.nanoTime() - start;
                memory.put("loaded", memorySnapshot());
                if (control) {
                    warmup = 0;
                    rounds = 0;
                } else {
                    for (int i = 0; i < warmup; i++) {
                        detector.run(image);
                    }
                    for (int i = 0; i < rounds; i++) {
                        samples.add(detector.run(image));
                    }
                }
                memory.put("after", memorySnapshot());
                if (detector instanceof YuNetDetector ort) {
                    inputTensorSha256 = ort.inputTensorSha256();
                }
            }
            JSONArray results = new JSONArray();
            for (Detector.Sample sample : samples) {
                JSONArray boxes = new JSONArray();
                for (float[] box : sample.boxes) {
                    boxes.put(new JSONArray(box));
                }
                results.put(new JSONObject()
                        .put("preprocess_ns", sample.preprocessNs)
                        .put("inference_ns", sample.inferenceNs)
                        .put("postprocess_ns", sample.postprocessNs)
                        .put("total_ns", sample.preprocessNs + sample.inferenceNs + sample.postprocessNs)
                        .put("boxes", boxes));
            }
            JSONObject report = new JSONObject().put("status", "complete").put("mode", mode)
                    .put("model", control ? JSONObject.NULL : modelName).put("input", inputName)
                    .put("width", image.cols()).put("height", image.rows())
                    .put("warmup", warmup).put("rounds", rounds)
                    .put("load_ns", loadNs).put("memory", memory).put("samples", results);
            if (inputTensorSha256 != null) {
                report.put("input_tensor_sha256", inputTensorSha256);
            }
            return report;
        } finally {
            image.release();
        }
    }

    private static Detector createDetector(File model, String mode) throws Exception {
        if (mode.equals("cv")) {
            return new OpenCvDetector(model);
        }
        return new YuNetDetector(model, mode);
    }

    private static JSONObject memorySnapshot() throws JSONException {
        Debug.MemoryInfo info = new Debug.MemoryInfo();
        Debug.getMemoryInfo(info);
        Runtime runtime = Runtime.getRuntime();
        return new JSONObject()
                .put("pss_kib", info.getTotalPss())
                .put("java_heap_bytes", runtime.totalMemory() - runtime.freeMemory())
                .put("native_heap_bytes", Debug.getNativeHeapAllocatedSize());
    }

    private static void write(AtomicFile destination, JSONObject body) throws IOException {
        FileOutputStream stream = destination.startWrite();
        try {
            stream.write(body.toString().getBytes(StandardCharsets.UTF_8));
            destination.finishWrite(stream);
        } catch (IOException error) {
            destination.failWrite(stream);
            throw error;
        }
    }
}
