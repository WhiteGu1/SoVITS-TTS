package com.example.simpletts;

import android.content.Context;
import android.os.Build;
import android.os.Process;
import android.system.Os;
import android.util.Log;

import org.json.JSONArray;
import org.json.JSONObject;

import java.io.BufferedReader;
import java.io.File;
import java.io.FileInputStream;
import java.io.FileReader;
import java.io.IOException;
import java.nio.ByteBuffer;
import java.nio.ByteOrder;
import java.nio.FloatBuffer;
import java.nio.IntBuffer;
import java.nio.LongBuffer;
import java.nio.channels.FileChannel;
import java.util.ArrayList;
import java.util.Arrays;
import java.util.Collections;
import java.util.HashMap;
import java.util.LinkedHashMap;
import java.util.List;
import java.util.Locale;
import java.util.Map;
import java.util.Random;
import java.util.concurrent.ExecutorService;
import java.util.concurrent.Executors;
import java.util.concurrent.Future;
import java.util.concurrent.atomic.AtomicBoolean;
import java.util.concurrent.atomic.AtomicLong;

import ai.onnxruntime.OnnxTensor;
import ai.onnxruntime.OrtEnvironment;
import ai.onnxruntime.OrtSession;
import ai.onnxruntime.OrtLoggingLevel;

/**
 * Heterogeneous Qualcomm QNN HTP NPU + ARMv9 INT8 Intra-Sentence Streaming Engine (v3_onnx_npu).
 *
 * Compatible across Snapdragon generations out-of-the-box:
 *  - Snapdragon 7+ Gen 2 / 8+ Gen 1 / 8 Gen 2 (SM7475 / SM8475 / SM8550 -> Hexagon HTP v73)
 *  - Snapdragon 8 Gen 3 (SM8650 -> Hexagon HTP v75)
 *  - Snapdragon 8 Elite / 8e (SM8750 -> Hexagon HTP v79)
 *  - Non-Snapdragon devices -> automatic XNNPACK / 4-core CPU fallback
 *
 * Pipeline Parallelism:
 *  - Producer thread (ARMv9 big cores, INT8 DynamicQuantizeMatMul): decodes semantic tokens with
 *    zero-copy pre-allocated ByteBuffer KV-cache ([past_len, 24, 2, 16, 32]).
 *  - Consumer thread (Hexagon HTP NPU FP16): runs phase-coherent Flow + Static 4D HiFi-GAN Vocoder
 *    ([1, 192, 1, 64] -> 40,960 samples) concurrently while GPT continues generating subsequent chunks,
 *    streaming the first 0.56s audio packet as soon as ~19 semantic tokens are ready!
 */
public class OrtnpuEngine {
    private static final String TAG = "OrtnpuEngine";

    public static final int SAMPLE_RATE = 32000;
    private static final int MODEL_DIM = 512;
    private static final int NUM_LAYERS = 24;
    private static final int NUM_HEADS = 16;
    private static final int HEAD_DIM = 32;
    private static final int KV_FLOATS_PER_TOKEN = NUM_LAYERS * 2 * NUM_HEADS * HEAD_DIM; // 49,152 floats = 192 KB
    private static final int MAX_KV_TOKENS = 540;
    private static final int VOCAB_LOGITS = 1025;
    private static final int MAX_UTT_Z_FRAMES = 3200;

    private static final float SILENCE_TRIM_THRESHOLD = 0.0055f;
    private static final int SILENCE_HEAD_KEEP = (int) (SAMPLE_RATE * 0.025f); // 25ms crisp onset
    private static final int SILENCE_TAIL_KEEP = (int) (SAMPLE_RATE * 0.050f); // 50ms natural tail
    private static final int EDGE_FADE_SAMPLES = 160; // 5ms click-free fade

    public interface LogSink {
        void log(String msg);
    }

    public interface PcmPacketSink {
        void onPcmPacket(byte[] pcm16Bytes, boolean isFirstPacketOfSentence);
    }

    private final LogSink logger;

    private OrtEnvironment ortEnv;
    private OrtSession sessT2s;
    private OrtSession sessEncFlow;
    private OrtSession sessHifigan;

    private boolean usingQnnNpu = false;
    private String backendSummary = "UNLOADED";
    private String modelName = "";
    private String modelVersion = "";

    // Streaming window geometry (loaded from metadata.json)
    private int hopLength = 640;
    private int windowFrames = 48;
    private int padLeft = 8;
    private int padRight = 8;
    private int coreMax = 32;
    private int xfadeFrames = 2;
    private int firstCoreFrames = 14;
    private float[] xfadeWeights;

    // Sampling & Dual-Prompt config
    private int defaultTopK = 15;
    private float defaultTopP = 0.6f;
    private float defaultTemperature = 0.55f;
    private boolean hasDualPrompt = true;
    private int eosId = 1024;
    private int earlyStopNum = 1500;
    private float textXScale = 1.0f;
    private float textAlpha = 1.0f;
    private float audioXScale = 1.0f;
    private float audioAlpha = 1.0f;

    // Pre-fused constant tables from prompts_and_tables.bin
    private int[] isZhSym;
    private int[] promptsJa;
    private float[] refXJa;       // [refLenJa * 512]
    private int refLenJa;
    private float[] promptPosJa;  // [yLenJa * 512]
    private int yLenJa;

    private int[] promptsZh;
    private float[] refXZh;       // [refLenZh * 512]
    private int refLenZh;
    private float[] promptPosZh;  // [yLenZh * 512]
    private int yLenZh;

    private float[] textEmbFused; // [numSym * 512]
    private float[] textPe;       // [maxTextPe * 512]
    private int maxTextPe;
    private float[] audioEmbW;    // [1025 * 512]
    private float[] audioPe;      // [maxAudioPe * 512]
    private int maxAudioPe;

    // Reusable zero-copy direct buffers (allocated once, zero GC during autoregressive loop!)
    private FloatBuffer kvDirectFloatBuf;
    private FloatBuffer emptyKvBuf;
    private FloatBuffer stepInDirectBuf;
    private FloatBuffer zeroBiasDirectBuf;
    private FloatBuffer zWinDirectBuf;
    private float[] preGeneratedNoise; // [192 * MAX_UTT_Z_FRAMES]

    // Bounded LRU cache for 0ms replay of repeated short utterances
    private final Map<String, byte[]> pcmCache = new LinkedHashMap<String, byte[]>(20, 0.75f, true) {
        @Override
        protected boolean removeEldestEntry(Map.Entry<String, byte[]> eldest) {
            return size() > 12;
        }
    };

    private volatile long lastTtfaMs = 0L;

    public OrtnpuEngine(LogSink logger) {
        this.logger = logger;
    }

    private void log(String msg) {
        Log.d(TAG, msg);
        if (logger != null) logger.log(msg);
    }

    public boolean isUsingQnnNpu() { return usingQnnNpu; }
    public String getBackendSummary() { return backendSummary; }
    public String getModelName() { return modelName; }
    public String getModelVersion() { return modelVersion; }
    public long getLastTtfaMs() { return lastTtfaMs; }

    private static String detectSocTag() {
        String soc = "";
        if (Build.VERSION.SDK_INT >= Build.VERSION_CODES.S && Build.SOC_MODEL != null) {
            soc = Build.SOC_MODEL.trim();
        }
        if (soc.isEmpty() || "unknown".equalsIgnoreCase(soc)) {
            soc = Build.BOARD != null ? Build.BOARD.trim() : "snapdragon";
        }
        return soc.replaceAll("[^A-Za-z0-9_\\-]", "_");
    }

    private static void configureDspEnvironment(Context context) {
        if (context == null) return;
        try {
            String nativeDir = context.getApplicationInfo().nativeLibraryDir;
            String dspSearch = nativeDir
                + ";/vendor/dsp/cdsp;/vendor/lib/rfsa/adsp;/system/lib/rfsa/adsp;/vendor/dsp;/dsp";
            Os.setenv("ADSP_LIBRARY_PATH", dspSearch, true);
            Os.setenv("CDSP_LIBRARY_PATH", dspSearch, true);
        } catch (Throwable t) {
            Log.w(TAG, "Failed to set ADSP_LIBRARY_PATH: " + t.getMessage());
        }
    }

    public synchronized boolean load(File modelDir, Context context) {
        close();
        long t0 = System.currentTimeMillis();
        try {
            File metaFile = new File(modelDir, "metadata.json");
            File binFile = new File(modelDir, "prompts_and_tables.bin");
            File t2sFile = new File(modelDir, "t2s_int8.onnx");
            File encFile = new File(modelDir, "vits_enc_flow.onnx");
            File decFile = new File(modelDir, "hifigan_dec.onnx");

            for (File f : new File[]{metaFile, binFile, t2sFile, encFile, decFile}) {
                if (!f.exists()) {
                    log("ERROR: Missing required v3_onnx_npu file: " + f.getAbsolutePath());
                    return false;
                }
            }

            configureDspEnvironment(context);

            // 1. Parse metadata & binary prompt/embedding tables
            JSONObject meta = new JSONObject(readTextFile(metaFile));
            modelName = meta.optString("model_name", modelDir.getParentFile() != null ? modelDir.getParentFile().getName() : "onnx_npu");
            modelVersion = meta.optString("version", "v2Pro");
            hopLength = meta.optInt("hop_length", 640);
            windowFrames = meta.optInt("window_frames", 48);
            padLeft = meta.optInt("pad_left", 8);
            padRight = meta.optInt("pad_right", 8);
            xfadeFrames = meta.optInt("xfade_frames", 2);
            firstCoreFrames = meta.optInt("first_core_frames", 14);
            coreMax = windowFrames - padLeft - padRight;

            defaultTopK = meta.optInt("top_k", 15);
            defaultTopP = (float) meta.optDouble("top_p", 0.6);
            defaultTemperature = (float) meta.optDouble("temperature", 0.55);
            hasDualPrompt = meta.optBoolean("has_dual_prompt", true);
            eosId = meta.optInt("eos_id", 1024);
            earlyStopNum = meta.optInt("early_stop_num", 1500);
            textXScale = (float) meta.optDouble("text_x_scale", Math.sqrt(MODEL_DIM));
            textAlpha = (float) meta.optDouble("text_alpha", 1.0);
            audioXScale = (float) meta.optDouble("audio_x_scale", Math.sqrt(MODEL_DIM));
            audioAlpha = (float) meta.optDouble("audio_alpha", 1.0);

            int xfadeSamples = xfadeFrames * hopLength;
            xfadeWeights = new float[xfadeSamples];
            for (int k = 0; k < xfadeSamples; k++) {
                xfadeWeights[k] = 0.5f * (1.0f - (float) Math.cos(Math.PI * (k + 0.5) / xfadeSamples));
            }

            loadBinaryTables(binFile, meta.getJSONObject("tables"));

            // 2. Allocate reusable direct buffers once
            kvDirectFloatBuf = ByteBuffer.allocateDirect(MAX_KV_TOKENS * KV_FLOATS_PER_TOKEN * 4)
                .order(ByteOrder.nativeOrder()).asFloatBuffer();
            emptyKvBuf = ByteBuffer.allocateDirect(4).order(ByteOrder.nativeOrder()).asFloatBuffer();
            emptyKvBuf.limit(0);
            stepInDirectBuf = ByteBuffer.allocateDirect(MODEL_DIM * 4)
                .order(ByteOrder.nativeOrder()).asFloatBuffer();
            zeroBiasDirectBuf = ByteBuffer.allocateDirect(4)
                .order(ByteOrder.nativeOrder()).asFloatBuffer();
            zeroBiasDirectBuf.put(0, 0.0f);
            zWinDirectBuf = ByteBuffer.allocateDirect(192 * windowFrames * 4)
                .order(ByteOrder.nativeOrder()).asFloatBuffer();

            preGeneratedNoise = new float[192 * MAX_UTT_Z_FRAMES];
            Random noiseRng = new Random(20260604L);
            for (int i = 0; i < preGeneratedNoise.length; i++) {
                preGeneratedNoise[i] = (float) (noiseRng.nextGaussian() * 0.5);
            }

            // 3. Initialize ONNX Runtime Environment & 3 Specialized Sessions
            ortEnv = OrtEnvironment.getEnvironment(OrtLoggingLevel.ORT_LOGGING_LEVEL_WARNING, "SimpleTTS");

            int cores = Runtime.getRuntime().availableProcessors();
            int bigThreads = (cores >= 8) ? 4 : Math.max(2, Math.min(4, cores));

            // 3a. Unified INT8 GPT Session (ARMv9 i8mm / SDOT MLAS kernels on 4 big cores)
            long tGpt = System.currentTimeMillis();
            try (OrtSession.SessionOptions t2sOpts = new OrtSession.SessionOptions()) {
                t2sOpts.setIntraOpNumThreads(bigThreads);
                t2sOpts.setInterOpNumThreads(1);
                t2sOpts.setOptimizationLevel(OrtSession.SessionOptions.OptLevel.ALL_OPT);
                t2sOpts.setMemoryPatternOptimization(true);
                t2sOpts.setCPUArenaAllocator(true);
                sessT2s = ortEnv.createSession(t2sFile.getAbsolutePath(), t2sOpts);
            }
            long dtGpt = System.currentTimeMillis() - tGpt;

            // 3b. Phase-Coherent Flow Session (2 threads so it never contends with 4-thread GPT on big cores)
            long tEnc = System.currentTimeMillis();
            try (OrtSession.SessionOptions encOpts = new OrtSession.SessionOptions()) {
                encOpts.setIntraOpNumThreads(Math.max(2, bigThreads / 2));
                encOpts.setInterOpNumThreads(1);
                encOpts.setOptimizationLevel(OrtSession.SessionOptions.OptLevel.ALL_OPT);
                encOpts.setMemoryPatternOptimization(true);
                sessEncFlow = ortEnv.createSession(encFile.getAbsolutePath(), encOpts);
            }
            long dtEnc = System.currentTimeMillis() - tEnc;

            // 3c. Static 4D HiFi-GAN Vocoder on Qualcomm QNN HTP NPU (with per-SoC on-device context binary cache!)
            long tDec = System.currentTimeMillis();
            String socTag = detectSocTag();
            sessHifigan = createHifiganNpuOrFallbackSession(decFile, context, socTag, bigThreads);
            long dtDec = System.currentTimeMillis() - tDec;

            // Quick 1-pass NPU warmup so HTP clocks & FastRPC buffers are hot before user taps speak
            warmupHifiganSession();

            long totalMs = System.currentTimeMillis() - t0;
            log(String.format(Locale.ROOT,
                "OrtnpuEngine READY [%s] backend=%s | load total=%dms (gpt=%dms, flow=%dms, vocoder=%dms)",
                modelName, backendSummary, totalMs, dtGpt, dtEnc, dtDec));
            return true;
        } catch (Throwable t) {
            Log.e(TAG, "OrtnpuEngine load failed: " + t.getMessage(), t);
            log("ERROR OrtnpuEngine.load: " + t.getClass().getSimpleName() + ": " + t.getMessage());
            close();
            return false;
        }
    }

    private OrtSession createHifiganNpuOrFallbackSession(File decFile, Context context, String socTag, int cpuThreads)
            throws Exception {
        usingQnnNpu = false;
        String nativeDir = (context != null) ? context.getApplicationInfo().nativeLibraryDir : null;
        File qnnHtpSo = (nativeDir != null) ? new File(nativeDir, "libQnnHtp.so") : null;
        String backendPath = (qnnHtpSo != null && qnnHtpSo.exists())
            ? qnnHtpSo.getAbsolutePath()
            : "libQnnHtp.so";

        Map<String, String> qnnOpts = new HashMap<>();
        qnnOpts.put("backend_path", backendPath);
        qnnOpts.put("htp_performance_mode", "burst");
        qnnOpts.put("enable_htp_fp16_precision", "1");
        qnnOpts.put("htp_graph_finalization_optimization_mode", "3");
        qnnOpts.put("qnn_context_priority", "high");

        File cacheBase = (context != null && context.getExternalCacheDir() != null)
            ? context.getExternalCacheDir()
            : (context != null ? context.getCacheDir() : decFile.getParentFile());
        File ctxDir = new File(cacheBase, "qnn_ctx_v1");
        if (!ctxDir.exists()) ctxDir.mkdirs();

        String cacheKey = modelName + "_dec4d_" + windowFrames + "_" + socTag + "_" + decFile.length() + "_" + (decFile.lastModified() / 1000L);
        File ctxFile = new File(ctxDir, cacheKey + ".ctx.onnx");
        File tmpCtxFile = new File(ctxDir, cacheKey + "_tmp.ctx.onnx");

        // Fast path: load already-compiled Hexagon HTP context binary for this exact SoC (< 400ms!)
        if (ctxFile.exists() && ctxFile.length() > 4096) {
            try (OrtSession.SessionOptions opts = new OrtSession.SessionOptions()) {
                opts.setOptimizationLevel(OrtSession.SessionOptions.OptLevel.NO_OPT);
                opts.addQnn(qnnOpts);
                OrtSession s = ortEnv.createSession(ctxFile.getAbsolutePath(), opts);
                usingQnnNpu = true;
                backendSummary = "QNN_HTP_NPU (" + socTag + " cached)";
                log("Loaded cached Hexagon HTP context binary: " + ctxFile.getName()
                    + " (" + (ctxFile.length() / 1048576) + " MB)");
                return s;
            } catch (Throwable cachedErr) {
                log("WARN cached QNN context reload failed (" + cachedErr.getMessage() + "), recompiling for " + socTag);
                try { ctxFile.delete(); } catch (Exception ignored) {}
            }
        }

        // First-run on this SoC (e.g. SM7475 v73 or SM8750 Snapdragon 8 Elite v79): compile ONNX -> HTP & save cache!
        try {
            if (tmpCtxFile.exists()) tmpCtxFile.delete();
            try (OrtSession.SessionOptions opts = new OrtSession.SessionOptions()) {
                opts.setOptimizationLevel(OrtSession.SessionOptions.OptLevel.ALL_OPT);
                opts.addConfigEntry("ep.context_enable", "1");
                opts.addConfigEntry("ep.context_embed_mode", "1");
                opts.addConfigEntry("ep.context_file_path", tmpCtxFile.getAbsolutePath());
                opts.addQnn(qnnOpts);
                OrtSession s = ortEnv.createSession(decFile.getAbsolutePath(), opts);
                if (tmpCtxFile.exists() && tmpCtxFile.length() > 4096) {
                    if (ctxFile.exists()) ctxFile.delete();
                    boolean renamed = tmpCtxFile.renameTo(ctxFile);
                    log("Compiled & cached Hexagon HTP NPU binary for " + socTag + ": "
                        + ctxFile.getName() + " (renamed=" + renamed + ", " + (ctxFile.length() / 1048576) + " MB)");
                }
                usingQnnNpu = true;
                backendSummary = "QNN_HTP_NPU (" + socTag + ")";
                return s;
            }
        } catch (Throwable qnnCompileErr) {
            log("WARN QNN context-cache compile failed (" + qnnCompileErr.getMessage() + "), retrying direct QNN EP...");
            try { if (tmpCtxFile.exists()) tmpCtxFile.delete(); } catch (Exception ignored) {}
            try (OrtSession.SessionOptions opts = new OrtSession.SessionOptions()) {
                opts.setOptimizationLevel(OrtSession.SessionOptions.OptLevel.ALL_OPT);
                opts.addQnn(qnnOpts);
                OrtSession s = ortEnv.createSession(decFile.getAbsolutePath(), opts);
                usingQnnNpu = true;
                backendSummary = "QNN_HTP_NPU (" + socTag + " direct)";
                return s;
            } catch (Throwable directQnnErr) {
                log("WARN QNN HTP unavailable on this device (" + directQnnErr.getMessage()
                    + "); falling back to XNNPACK/CPU");
            }
        }

        // Universal non-Snapdragon fallback: XNNPACK + 4-core CPU
        try (OrtSession.SessionOptions cpuOpts = new OrtSession.SessionOptions()) {
            cpuOpts.setIntraOpNumThreads(cpuThreads);
            cpuOpts.setInterOpNumThreads(1);
            cpuOpts.setOptimizationLevel(OrtSession.SessionOptions.OptLevel.ALL_OPT);
            try {
                Map<String, String> xnn = new HashMap<>();
                xnn.put("intra_op_num_threads", String.valueOf(cpuThreads));
                cpuOpts.addXnnpack(xnn);
                backendSummary = "CPU_XNNPACK (" + cpuThreads + "T)";
            } catch (Throwable ignored) {
                backendSummary = "CPU_MLAS (" + cpuThreads + "T)";
            }
            return ortEnv.createSession(decFile.getAbsolutePath(), cpuOpts);
        }
    }

    private void warmupHifiganSession() {
        // Warm up GPT arena, Flow arena, and Hexagon HTP FastRPC burst clocks so first user utterance has zero cold-arena penalty!
        try {
            if (sessT2s != null) {
                FloatBuffer wx = ByteBuffer.allocateDirect(4 * MODEL_DIM * 4).order(ByteOrder.nativeOrder()).asFloatBuffer();
                wx.limit(4 * MODEL_DIM);
                FloatBuffer wb = ByteBuffer.allocateDirect(16 * 4).order(ByteOrder.nativeOrder()).asFloatBuffer();
                wb.limit(16);
                emptyKvBuf.position(0).limit(0);
                try (OnnxTensor xt = OnnxTensor.createTensor(ortEnv, wx, new long[]{4, MODEL_DIM});
                     OnnxTensor kt = OnnxTensor.createTensor(ortEnv, emptyKvBuf, new long[]{0, NUM_LAYERS, 2, NUM_HEADS, HEAD_DIM});
                     OnnxTensor bt = OnnxTensor.createTensor(ortEnv, wb, new long[]{1, 4, 4})) {
                    Map<String, OnnxTensor> m = new HashMap<>(4);
                    m.put("x", xt);
                    m.put("past_kv", kt);
                    m.put("attn_bias", bt);
                    try (OrtSession.Result r = sessT2s.run(m)) {
                        FloatBuffer initKv = ((OnnxTensor) r.get(1)).getFloatBuffer();
                        kvDirectFloatBuf.clear();
                        kvDirectFloatBuf.put(initKv);
                    }
                }
                stepInDirectBuf.position(0).limit(MODEL_DIM);
                kvDirectFloatBuf.position(0).limit(4 * KV_FLOATS_PER_TOKEN);
                zeroBiasDirectBuf.position(0).limit(1);
                try (OnnxTensor xt1 = OnnxTensor.createTensor(ortEnv, stepInDirectBuf, new long[]{1, MODEL_DIM});
                     OnnxTensor kt1 = OnnxTensor.createTensor(ortEnv, kvDirectFloatBuf.slice(), new long[]{4, NUM_LAYERS, 2, NUM_HEADS, HEAD_DIM});
                     OnnxTensor bt1 = OnnxTensor.createTensor(ortEnv, zeroBiasDirectBuf, new long[]{1, 1, 1})) {
                    Map<String, OnnxTensor> m1 = new HashMap<>(4);
                    m1.put("x", xt1);
                    m1.put("past_kv", kt1);
                    m1.put("attn_bias", bt1);
                    try (OrtSession.Result ignored = sessT2s.run(m1)) {}
                }
            }
            if (sessEncFlow != null) {
                long[] wt = new long[]{222, 229, 3};
                long[] ws = new long[]{10, 20, 30, 40};
                FloatBuffer we = ByteBuffer.allocateDirect(192 * 8 * 4).order(ByteOrder.nativeOrder()).asFloatBuffer();
                we.limit(192 * 8);
                try (OnnxTensor tt = OnnxTensor.createTensor(ortEnv, LongBuffer.wrap(wt), new long[]{1, 3});
                     OnnxTensor st = OnnxTensor.createTensor(ortEnv, LongBuffer.wrap(ws), new long[]{1, 1, 4});
                     OnnxTensor et = OnnxTensor.createTensor(ortEnv, we, new long[]{1, 192, 8})) {
                    Map<String, OnnxTensor> me = new HashMap<>(4);
                    me.put("text_seq", tt);
                    me.put("pred_semantic", st);
                    me.put("eps", et);
                    try (OrtSession.Result ignored = sessEncFlow.run(me)) {}
                }
            }
            if (sessHifigan != null) {
                zWinDirectBuf.clear();
                for (int i = 0; i < 192 * windowFrames; i++) zWinDirectBuf.put(i, 0.0f);
                zWinDirectBuf.position(0).limit(192 * windowFrames);
                try (OnnxTensor zTensor = OnnxTensor.createTensor(ortEnv, zWinDirectBuf, new long[]{1, 192, 1, windowFrames});
                     OrtSession.Result ignored = sessHifigan.run(Collections.singletonMap("z_chunk", zTensor))) {}
            }
        } catch (Throwable t) {
            log("WARN warmupSessions: " + t.getMessage());
        }
    }

    private void loadBinaryTables(File binFile, JSONObject tablesJson) throws Exception {
        ByteBuffer rawBuf;
        try (FileInputStream fis = new FileInputStream(binFile);
             FileChannel ch = fis.getChannel()) {
            rawBuf = ByteBuffer.allocate((int) ch.size()).order(ByteOrder.LITTLE_ENDIAN);
            while (rawBuf.hasRemaining()) {
                if (ch.read(rawBuf) < 0) break;
            }
        }

        isZhSym = readIntTable(rawBuf, tablesJson.getJSONObject("is_zh_sym"));
        promptsJa = readIntTable(rawBuf, tablesJson.getJSONObject("prompts_ja"));
        JSONObject rxJaMeta = tablesJson.getJSONObject("ref_x_ja");
        refLenJa = rxJaMeta.getJSONArray("shape").getInt(0);
        refXJa = readFloatTable(rawBuf, rxJaMeta);

        JSONObject ppJaMeta = tablesJson.getJSONObject("prompt_pos_ja");
        yLenJa = ppJaMeta.getJSONArray("shape").getInt(0);
        promptPosJa = readFloatTable(rawBuf, ppJaMeta);

        promptsZh = readIntTable(rawBuf, tablesJson.getJSONObject("prompts_zh"));
        JSONObject rxZhMeta = tablesJson.getJSONObject("ref_x_zh");
        refLenZh = rxZhMeta.getJSONArray("shape").getInt(0);
        refXZh = readFloatTable(rawBuf, rxZhMeta);

        JSONObject ppZhMeta = tablesJson.getJSONObject("prompt_pos_zh");
        yLenZh = ppZhMeta.getJSONArray("shape").getInt(0);
        promptPosZh = readFloatTable(rawBuf, ppZhMeta);

        textEmbFused = readFloatTable(rawBuf, tablesJson.getJSONObject("text_emb_fused"));
        JSONObject tpeMeta = tablesJson.getJSONObject("text_pe");
        maxTextPe = tpeMeta.getJSONArray("shape").getInt(0);
        textPe = readFloatTable(rawBuf, tpeMeta);

        audioEmbW = readFloatTable(rawBuf, tablesJson.getJSONObject("audio_emb_w"));
        JSONObject apeMeta = tablesJson.getJSONObject("audio_pe");
        maxAudioPe = apeMeta.getJSONArray("shape").getInt(0);
        audioPe = readFloatTable(rawBuf, apeMeta);
    }

    private static int[] readIntTable(ByteBuffer rawBuf, JSONObject info) throws Exception {
        int offset = info.getInt("offset");
        int count = info.getInt("bytes") / 4;
        ByteBuffer dup = rawBuf.duplicate().order(ByteOrder.LITTLE_ENDIAN);
        dup.position(offset).limit(offset + count * 4);
        int[] dst = new int[count];
        dup.asIntBuffer().get(dst);
        return dst;
    }

    private static float[] readFloatTable(ByteBuffer rawBuf, JSONObject info) throws Exception {
        int offset = info.getInt("offset");
        int count = info.getInt("bytes") / 4;
        ByteBuffer dup = rawBuf.duplicate().order(ByteOrder.LITTLE_ENDIAN);
        dup.position(offset).limit(offset + count * 4);
        float[] dst = new float[count];
        dup.asFloatBuffer().get(dst);
        return dst;
    }

    /**
     * Stream-synthesize a single sentence with heterogeneous CPU-GPT || NPU-Vocoder pipeline parallelism.
     * Emits the first ~0.56s audio packet immediately after ~19 semantic tokens (~180-260ms TTFA!).
     */
    public synchronized boolean synthesizeSentenceStreaming(
            String sentenceLabel,
            long[] rawPhoneIds,
            float speed,
            long requestStartMs,
            AtomicBoolean recordFirstPacket,
            AtomicBoolean stopFlag,
            PcmPacketSink packetSink) {
        if (sessT2s == null || sessEncFlow == null || sessHifigan == null || rawPhoneIds == null || rawPhoneIds.length == 0) {
            return false;
        }

        // Normalize any internal sentence-ending punctuation IDs (0='!', 3='.', 4='?') to comma 1=','
        final long[] tIds = Arrays.copyOf(rawPhoneIds, rawPhoneIds.length);
        if (tIds.length > 2) {
            for (int i = 0; i < tIds.length - 1; i++) {
                long id = tIds[i];
                if (id == 3L || id == 0L || id == 4L) {
                    tIds[i] = 1L;
                }
            }
        }

        final String cacheKey = modelName + "|" + String.format(Locale.ROOT, "%.2f", speed) + "|" + Arrays.toString(tIds);
        synchronized (pcmCache) {
            byte[] cachedPcm = pcmCache.get(cacheKey);
            if (cachedPcm != null && cachedPcm.length > 0) {
                if (recordFirstPacket.compareAndSet(true, false)) {
                    lastTtfaMs = Math.max(1L, System.currentTimeMillis() - requestStartMs);
                }
                log("Cache HIT (0ms) for \"" + sentenceLabel + "\" ("
                    + String.format(Locale.ROOT, "%.2fs", (cachedPcm.length / 2f) / SAMPLE_RATE) + ")");
                if (packetSink != null) packetSink.onPcmPacket(cachedPcm, true);
                return true;
            }
        }

        int prevPrio = Process.getThreadPriority(Process.myTid());
        try {
            Process.setThreadPriority(Process.THREAD_PRIORITY_URGENT_AUDIO);
        } catch (Throwable ignored) {}

        final long sentT0 = System.currentTimeMillis();
        ExecutorService vocoderExec = Executors.newSingleThreadExecutor(r -> {
            Thread t = new Thread(r, "SimpleTTS-NpuVocoder");
            t.setPriority(Thread.MAX_PRIORITY);
            return t;
        });

        try {
            // 1. Auto-select Mandarin vs Japanese prompt
            boolean useZh = false;
            if (hasDualPrompt) {
                for (long id : tIds) {
                    if (id >= 0 && id < isZhSym.length && isZhSym[(int) id] > 0) {
                        useZh = true;
                        break;
                    }
                }
            }

            final float[] refX = useZh ? refXZh : refXJa;
            final int refLen = useZh ? refLenZh : refLenJa;
            final float[] promptPos = useZh ? promptPosZh : promptPosJa;
            final int yLen = useZh ? yLenZh : yLenJa;
            final int[] promptTokens = useZh ? promptsZh : promptsJa;

            final int tLen = tIds.length;
            final int xLen = refLen + tLen;
            final int srcLen = xLen + yLen;

            // 2. Build prefill input xy [srcLen, 512] + causal prompt mask [1, srcLen, srcLen]
            FloatBuffer xyBuf = ByteBuffer.allocateDirect(srcLen * MODEL_DIM * 4)
                .order(ByteOrder.nativeOrder()).asFloatBuffer();
            int maxPeRow = maxTextPe - 1;
            for (int r = 0; r < refLen; r++) {
                int peOff = Math.min(r, maxPeRow) * MODEL_DIM;
                int rxOff = r * MODEL_DIM;
                for (int d = 0; d < MODEL_DIM; d++) {
                    xyBuf.put(refX[rxOff + d] * textXScale + textAlpha * textPe[peOff + d]);
                }
            }
            int vocabRows = textEmbFused.length / MODEL_DIM;
            for (int ti = 0; ti < tLen; ti++) {
                int sym = (int) tIds[ti];
                if (sym < 0 || sym >= vocabRows) sym = 86;
                int embOff = sym * MODEL_DIM;
                int peOff = Math.min(refLen + ti, maxPeRow) * MODEL_DIM;
                for (int d = 0; d < MODEL_DIM; d++) {
                    xyBuf.put(textEmbFused[embOff + d] * textXScale + textAlpha * textPe[peOff + d]);
                }
            }
            xyBuf.put(promptPos, 0, yLen * MODEL_DIM);
            xyBuf.position(0).limit(srcLen * MODEL_DIM);

            float[] biasArr = new float[srcLen * srcLen];
            for (int r = 0; r < xLen; r++) {
                int rowOff = r * srcLen;
                Arrays.fill(biasArr, rowOff + xLen, rowOff + srcLen, -10000.0f);
            }
            for (int r = 0; r < yLen; r++) {
                int rowOff = (xLen + r) * srcLen;
                int maskStart = xLen + r + 1;
                if (maskStart < srcLen) {
                    Arrays.fill(biasArr, rowOff + maskStart, rowOff + srcLen, -10000.0f);
                }
            }
            FloatBuffer biasBuf = ByteBuffer.allocateDirect(biasArr.length * 4)
                .order(ByteOrder.nativeOrder()).asFloatBuffer();
            biasBuf.put(biasArr);
            biasBuf.position(0).limit(biasArr.length);

            // 3. Run T2S Prefill (past_len = 0)
            float[] firstLogits = new float[VOCAB_LOGITS];
            emptyKvBuf.position(0).limit(0);
            int curPos = srcLen;

            try (OnnxTensor xTen = OnnxTensor.createTensor(ortEnv, xyBuf, new long[]{srcLen, MODEL_DIM});
                 OnnxTensor kvTen = OnnxTensor.createTensor(ortEnv, emptyKvBuf, new long[]{0, NUM_LAYERS, 2, NUM_HEADS, HEAD_DIM});
                 OnnxTensor bTen = OnnxTensor.createTensor(ortEnv, biasBuf, new long[]{1, srcLen, srcLen})) {
                Map<String, OnnxTensor> inputs = new HashMap<>(4);
                inputs.put("x", xTen);
                inputs.put("past_kv", kvTen);
                inputs.put("attn_bias", bTen);
                try (OrtSession.Result res = sessT2s.run(inputs)) {
                    OnnxTensor logOut = (OnnxTensor) res.get(0);
                    OnnxTensor kvOut = (OnnxTensor) res.get(1);
                    logOut.getFloatBuffer().get(firstLogits);
                    FloatBuffer initKv = kvOut.getFloatBuffer();
                    kvDirectFloatBuf.clear();
                    kvDirectFloatBuf.put(initKv);
                }
            }
            long prefillDoneMs = System.currentTimeMillis();

            // 4. Token sampling state & asynchronous NPU Vocoder Consumer state
            boolean[] seenTokens = new boolean[VOCAB_LOGITS + 1];
            for (int pt : promptTokens) {
                if (pt >= 0 && pt < seenTokens.length) seenTokens[pt] = true;
            }
            Random sampleRng = new Random();
            int maxSteps = Math.min(MAX_KV_TOKENS - srcLen - 2, Math.min(1500, Math.max(120, tLen * 25)));
            long[] genTokens = new long[maxSteps + 2];
            int genCount = 0;

            int tok0 = sampleToken(firstLogits, true, seenTokens, defaultTopK, defaultTopP, defaultTemperature, 1.35f, sampleRng);
            if (tok0 >= 0 && tok0 < seenTokens.length) seenTokens[tok0] = true;
            genTokens[genCount++] = tok0;

            // Async Vocoder state owned solely by vocoderExec single thread
            final int[] vocCursor = new int[]{0};
            final float[][] vocXfadeTail = new float[][]{null};
            final boolean[] emittedFirst = new boolean[]{false};
            final List<byte[]> allSentencePcm = new ArrayList<>();
            final AtomicLong vocTotalComputeMs = new AtomicLong(0L);
            final AtomicLong sentTtfaMs = new AtomicLong(-1L);
            final int noiseOffsetFrames = sampleRng.nextInt(256);
            List<Future<?>> pendingTasks = new ArrayList<>();

            // Helper that submits a snapshot of generated tokens [0..snapCount) to the NPU Vocoder thread
            final Runnable[] submitRef = new Runnable[1];
            class VocoderJob implements Runnable {
                final long[] snapSem;
                final boolean isFinal;
                VocoderJob(long[] snapSem, boolean isFinal) {
                    this.snapSem = snapSem;
                    this.isFinal = isFinal;
                }
                @Override
                public void run() {
                    if (stopFlag != null && stopFlag.get()) return;
                    try {
                        Process.setThreadPriority(Process.THREAD_PRIORITY_URGENT_AUDIO);
                    } catch (Throwable ignored) {}
                    long vt0 = System.currentTimeMillis();
                    try {
                        runVocoderStep(
                            tIds, snapSem, speed, noiseOffsetFrames, isFinal,
                            vocCursor, vocXfadeTail, emittedFirst,
                            requestStartMs, sentT0, recordFirstPacket, sentTtfaMs,
                            stopFlag, packetSink, allSentencePcm
                        );
                    } catch (Throwable e) {
                        log("ERROR in NpuVocoder job: " + e.getMessage());
                    } finally {
                        vocTotalComputeMs.addAndGet(System.currentTimeMillis() - vt0);
                    }
                }
            }

            int lastSubmittedZ = 0;
            float[] stepLogits = new float[VOCAB_LOGITS];
            final int minEosSteps = useZh
                ? Math.max(11, (int) (tLen * 1.62f))
                : Math.max(10, (int) (tLen * 0.65f));

            // 5. Autoregressive GPT Decode Loop (runs on CPU big cores IN PARALLEL with NPU Vocoder!)
            for (int idx = 1; idx < maxSteps; idx++) {
                if (stopFlag != null && stopFlag.get()) break;

                int prevTok = (int) genTokens[genCount - 1];
                int embOff = Math.max(0, Math.min(VOCAB_LOGITS - 1, prevTok)) * MODEL_DIM;
                int peOff = Math.min(yLen + idx - 1, maxAudioPe - 1) * MODEL_DIM;
                stepInDirectBuf.clear();
                for (int d = 0; d < MODEL_DIM; d++) {
                    stepInDirectBuf.put(audioEmbW[embOff + d] * audioXScale + audioAlpha * audioPe[peOff + d]);
                }
                stepInDirectBuf.position(0).limit(MODEL_DIM);

                kvDirectFloatBuf.position(0).limit(curPos * KV_FLOATS_PER_TOKEN);
                FloatBuffer pastView = kvDirectFloatBuf.slice();
                zeroBiasDirectBuf.position(0).limit(1);

                try (OnnxTensor xTen = OnnxTensor.createTensor(ortEnv, stepInDirectBuf, new long[]{1, MODEL_DIM});
                     OnnxTensor kvTen = OnnxTensor.createTensor(ortEnv, pastView, new long[]{curPos, NUM_LAYERS, 2, NUM_HEADS, HEAD_DIM});
                     OnnxTensor bTen = OnnxTensor.createTensor(ortEnv, zeroBiasDirectBuf, new long[]{1, 1, 1})) {
                    Map<String, OnnxTensor> inputs = new HashMap<>(4);
                    inputs.put("x", xTen);
                    inputs.put("past_kv", kvTen);
                    inputs.put("attn_bias", bTen);
                    try (OrtSession.Result res = sessT2s.run(inputs)) {
                        OnnxTensor logOut = (OnnxTensor) res.get(0);
                        OnnxTensor kvOut = (OnnxTensor) res.get(1);
                        logOut.getFloatBuffer().get(stepLogits);
                        FloatBuffer newKv = kvOut.getFloatBuffer();
                        kvDirectFloatBuf.limit((curPos + 1) * KV_FLOATS_PER_TOKEN);
                        kvDirectFloatBuf.position(curPos * KV_FLOATS_PER_TOKEN);
                        kvDirectFloatBuf.put(newKv);
                    }
                }
                curPos++;

                int argmaxAll = argmax(stepLogits, VOCAB_LOGITS);
                boolean maskEos = (idx < minEosSteps);
                int tok = sampleToken(stepLogits, maskEos, seenTokens, defaultTopK, defaultTopP, defaultTemperature, 1.35f, sampleRng);
                if (!maskEos && (argmaxAll == eosId || tok == eosId)) {
                    break;
                }
                if (tok >= 0 && tok < seenTokens.length) seenTokens[tok] = true;
                genTokens[genCount++] = tok;
                if (genCount > earlyStopNum) break;

                // Two-Gear Streaming Trigger:
                //  - Gear 1 (Packet 0): fire immediately at `firstCoreFrames` (~14 frames = 0.28s audio) for ultra-low TTFA!
                //  - Gear 2 (Packet 1+): batch 84 z-frames (~1.68s audio = ~3 NPU windows per flow call) so CPU Flow
                //    never contends with CPU GPT during mid-sentence token decoding!
                int estZ = estimateTargetZ(genCount, speed);
                int expectedBaseCursor = (lastSubmittedZ == 0) ? 0 : Math.max(0, lastSubmittedZ - padRight - xfadeFrames);
                int needCore = (lastSubmittedZ == 0) ? firstCoreFrames : 84;
                if (estZ - padRight - expectedBaseCursor >= needCore) {
                    long[] snap = Arrays.copyOf(genTokens, genCount);
                    pendingTasks.add(vocoderExec.submit(new VocoderJob(snap, false)));
                    lastSubmittedZ = estZ;
                }
            }

            long gptDoneMs = System.currentTimeMillis();

            // Submit final tail flush and await completion
            if (stopFlag == null || !stopFlag.get()) {
                long[] finalSnap = Arrays.copyOf(genTokens, genCount);
                pendingTasks.add(vocoderExec.submit(new VocoderJob(finalSnap, true)));
            }
            for (Future<?> f : pendingTasks) {
                if (stopFlag != null && stopFlag.get()) break;
                f.get();
            }

            if (stopFlag != null && stopFlag.get()) return !allSentencePcm.isEmpty();

            int totalPcmBytes = 0;
            for (byte[] b : allSentencePcm) totalPcmBytes += b.length;
            if (totalPcmBytes == 0) return false;

            // Cache complete sentence PCM for 0ms replay if <= 8s
            if (totalPcmBytes <= SAMPLE_RATE * 2 * 8) {
                byte[] merged = new byte[totalPcmBytes];
                int pos = 0;
                for (byte[] b : allSentencePcm) {
                    System.arraycopy(b, 0, merged, pos, b.length);
                    pos += b.length;
                }
                synchronized (pcmCache) {
                    pcmCache.put(cacheKey, merged);
                }
            }

            float audioSec = (totalPcmBytes / 2.0f) / SAMPLE_RATE;
            long wallMs = System.currentTimeMillis() - sentT0;
            long ttfa = sentTtfaMs.get() >= 0 ? sentTtfaMs.get() : wallMs;
            log(String.format(Locale.ROOT,
                "StreamSentence \"%s\" [%s] (ph=%d, sem=%d): audio=%.2fs | TTFA=%dms | wall=%dms (RTF=%.2f) | prefill=%dms gpt=%dms npuVoc=%dms",
                sentenceLabel, backendSummary, tLen, genCount, audioSec,
                ttfa, wallMs, (wallMs / 1000.0f) / Math.max(0.05f, audioSec),
                prefillDoneMs - sentT0, gptDoneMs - sentT0, vocTotalComputeMs.get()));
            return true;
        } catch (Throwable t) {
            Log.e(TAG, "synthesizeSentenceStreaming failed: " + t.getMessage(), t);
            log("ERROR synthesizeSentenceStreaming: " + t.getClass().getSimpleName() + ": " + t.getMessage());
            return false;
        } finally {
            vocoderExec.shutdownNow();
            try {
                Process.setThreadPriority(prevPrio);
            } catch (Throwable ignored) {}
        }
    }

    private int estimateTargetZ(int semTokens, float speed) {
        int raw = semTokens * 2;
        if (Math.abs(speed - 1.0f) < 1e-3f) return raw;
        return Math.max(2, (int) (raw / speed) + 1);
    }

    private void runVocoderStep(
            long[] tIds,
            long[] snapSem,
            float speed,
            int noiseOffsetFrames,
            boolean isFinal,
            int[] cursorRef,
            float[][] xfadeTailRef,
            boolean[] emittedFirstRef,
            long requestStartMs,
            long sentenceStartMs,
            AtomicBoolean recordFirstPacket,
            AtomicLong sentTtfaMs,
            AtomicBoolean stopFlag,
            PcmPacketSink packetSink,
            List<byte[]> allSentencePcm) throws Exception {

        int semLen = snapSem.length;
        if (semLen == 0) return;
        int targetZ = Math.min(MAX_UTT_Z_FRAMES - noiseOffsetFrames - 1, estimateTargetZ(semLen, speed));

        // Check before running enc_flow whether there are actually enough new frames to emit
        if (!isFinal) {
            int need = (cursorRef[0] == 0) ? firstCoreFrames : (coreMax - 2);
            if (targetZ - padRight - cursorRef[0] < need) {
                return;
            }
        } else if (targetZ - cursorRef[0] <= 0 && xfadeTailRef[0] == null) {
            return;
        }

        // 1. Run phase-coherent vits_enc_flow on prefix [0..semLen)
        float[] zFlat = new float[192 * targetZ];
        FloatBuffer epsBuf = ByteBuffer.allocateDirect(192 * targetZ * 4)
            .order(ByteOrder.nativeOrder()).asFloatBuffer();
        for (int c = 0; c < 192; c++) {
            int srcRow = c * MAX_UTT_Z_FRAMES + noiseOffsetFrames;
            epsBuf.put(preGeneratedNoise, srcRow, targetZ);
        }
        epsBuf.position(0).limit(192 * targetZ);

        try (OnnxTensor textTen = OnnxTensor.createTensor(ortEnv, LongBuffer.wrap(tIds), new long[]{1, tIds.length});
             OnnxTensor semTen = OnnxTensor.createTensor(ortEnv, LongBuffer.wrap(snapSem), new long[]{1, 1, semLen});
             OnnxTensor epsTen = OnnxTensor.createTensor(ortEnv, epsBuf, new long[]{1, 192, targetZ})) {
            Map<String, OnnxTensor> encIn = new HashMap<>(4);
            encIn.put("text_seq", textTen);
            encIn.put("pred_semantic", semTen);
            encIn.put("eps", epsTen);
            try (OrtSession.Result res = sessEncFlow.run(encIn)) {
                OnnxTensor zOut = (OnnxTensor) res.get(0);
                zOut.getFloatBuffer().get(zFlat);
            }
        }

        // 2. Sliding-window Static 4D NPU HiFi-GAN Vocoder ([1, 192, 1, 64] -> 40,960 samples)
        final int xfadeLen = xfadeFrames * hopLength;
        float[] wavWin = new float[windowFrames * hopLength];

        while (stopFlag == null || !stopFlag.get()) {
            int cursor = cursorRef[0];
            int L;
            int rCtx;
            if (!isFinal) {
                int need = (cursor == 0) ? firstCoreFrames : (coreMax - 2);
                int avail = targetZ - padRight - cursor;
                if (avail < need) break;
                L = Math.min(coreMax, avail);
                rCtx = Math.min(padRight, targetZ - (cursor + L));
            } else {
                int rem = targetZ - cursor;
                if (rem <= 0) break;
                L = Math.min(coreMax, rem);
                rCtx = Math.min(padRight, targetZ - (cursor + L));
            }

            int lCtx = Math.min(padLeft, cursor);
            int dstStart = padLeft - lCtx;
            int srcStart = cursor - lCtx;
            int copyLen = lCtx + L + rCtx;

            zWinDirectBuf.clear();
            for (int c = 0; c < 192; c++) {
                int dstRow = c * windowFrames;
                int srcRow = c * targetZ;
                for (int f = 0; f < dstStart; f++) zWinDirectBuf.put(dstRow + f, 0.0f);
                for (int f = 0; f < copyLen; f++) {
                    zWinDirectBuf.put(dstRow + dstStart + f, zFlat[srcRow + srcStart + f]);
                }
                for (int f = dstStart + copyLen; f < windowFrames; f++) {
                    zWinDirectBuf.put(dstRow + f, 0.0f);
                }
            }
            zWinDirectBuf.position(0).limit(192 * windowFrames);

            try (OnnxTensor zChunkTen = OnnxTensor.createTensor(ortEnv, zWinDirectBuf, new long[]{1, 192, 1, windowFrames});
                 OrtSession.Result decRes = sessHifigan.run(Collections.singletonMap("z_chunk", zChunkTen))) {
                OnnxTensor aOut = (OnnxTensor) decRes.get(0);
                aOut.getFloatBuffer().get(wavWin);
            }

            int segSamples = L * hopLength;
            float[] seg = Arrays.copyOfRange(wavWin, padLeft * hopLength, (padLeft + L) * hopLength);

            // Raised-cosine crossfade with previous chunk's overlap tail (zero seam clicks!)
            if (xfadeTailRef[0] != null) {
                float[] prevTail = xfadeTailRef[0];
                int ov = Math.min(xfadeLen, Math.min(prevTail.length, seg.length));
                for (int k = 0; k < ov; k++) {
                    float w = xfadeWeights[k];
                    seg[k] = prevTail[k] * (1.0f - w) + seg[k] * w;
                }
            }

            boolean isLastPiece = isFinal && (cursor + L >= targetZ);
            float[] emitFloats;
            if (isLastPiece) {
                emitFloats = seg;
                xfadeTailRef[0] = null;
                cursorRef[0] = cursor + L;
            } else if (segSamples > xfadeLen) {
                emitFloats = Arrays.copyOfRange(seg, 0, segSamples - xfadeLen);
                xfadeTailRef[0] = Arrays.copyOfRange(seg, segSamples - xfadeLen, segSamples);
                cursorRef[0] = cursor + (L - xfadeFrames);
            } else {
                emitFloats = new float[0];
                xfadeTailRef[0] = seg;
                cursorRef[0] = cursor + L;
            }

            if (emitFloats.length > 0) {
                boolean isFirstOfSent = !emittedFirstRef[0];
                if (isFirstOfSent) {
                    emitFloats = trimLeadingSilence(emitFloats);
                }
                if (isLastPiece) {
                    emitFloats = trimTrailingSilence(emitFloats);
                }
                if (emitFloats.length > 0) {
                    byte[] pcm = floatToPcm16Streaming(emitFloats, isFirstOfSent, isLastPiece);
                    emittedFirstRef[0] = true;
                    long now = System.currentTimeMillis();
                    sentTtfaMs.compareAndSet(-1L, Math.max(1L, now - sentenceStartMs));
                    if (recordFirstPacket.compareAndSet(true, false)) {
                        lastTtfaMs = Math.max(1L, now - requestStartMs);
                    }
                    allSentencePcm.add(pcm);
                    if (packetSink != null && (stopFlag == null || !stopFlag.get())) {
                        packetSink.onPcmPacket(pcm, isFirstOfSent);
                    }
                }
            }

            if (isLastPiece) break;
        }

        // Flush any residual crossfade tail on final step
        if (isFinal && xfadeTailRef[0] != null && xfadeTailRef[0].length > 0) {
            float[] tail = trimTrailingSilence(xfadeTailRef[0]);
            xfadeTailRef[0] = null;
            if (tail.length > 0) {
                boolean isFirst = !emittedFirstRef[0];
                byte[] pcm = floatToPcm16Streaming(tail, isFirst, true);
                emittedFirstRef[0] = true;
                long now = System.currentTimeMillis();
                sentTtfaMs.compareAndSet(-1L, Math.max(1L, now - sentenceStartMs));
                if (recordFirstPacket.compareAndSet(true, false)) {
                    lastTtfaMs = Math.max(1L, now - requestStartMs);
                }
                allSentencePcm.add(pcm);
                if (packetSink != null && (stopFlag == null || !stopFlag.get())) {
                    packetSink.onPcmPacket(pcm, isFirst);
                }
            }
        }
    }

    private static float[] trimLeadingSilence(float[] data) {
        int n = data.length;
        int first = 0;
        while (first < n && Math.abs(data[first]) < SILENCE_TRIM_THRESHOLD) {
            first++;
        }
        if (first >= n) return data;
        int start = Math.max(0, first - SILENCE_HEAD_KEEP);
        return (start == 0) ? data : Arrays.copyOfRange(data, start, n);
    }

    private static float[] trimTrailingSilence(float[] data) {
        int n = data.length;
        int last = n - 1;
        while (last > 0 && Math.abs(data[last]) < SILENCE_TRIM_THRESHOLD) {
            last--;
        }
        int end = Math.min(n, last + 1 + SILENCE_TAIL_KEEP);
        return (end >= n) ? data : Arrays.copyOfRange(data, 0, Math.max(320, end));
    }

    private static byte[] floatToPcm16Streaming(float[] data, boolean fadeHead, boolean fadeTail) {
        int n = data.length;
        int fade = Math.min(EDGE_FADE_SAMPLES, n / 4);
        ByteBuffer buf = ByteBuffer.allocate(n * 2).order(ByteOrder.LITTLE_ENDIAN);
        for (int i = 0; i < n; i++) {
            float v = data[i];
            if (fadeHead && fade > 0 && i < fade) {
                v *= (float) i / fade;
            }
            if (fadeTail && fade > 0 && i >= n - fade) {
                v *= (float) (n - 1 - i) / fade;
            }
            if (v > 0.99f) v = 0.99f;
            else if (v < -0.99f) v = -0.99f;
            buf.putShort((short) Math.round(v * 32767.0f));
        }
        return buf.array();
    }

    private static int argmax(float[] arr, int len) {
        int best = 0;
        float bestVal = arr[0];
        for (int i = 1; i < len; i++) {
            if (arr[i] > bestVal) {
                bestVal = arr[i];
                best = i;
            }
        }
        return best;
    }

    private static int sampleToken(
            float[] rawLogits,
            boolean excludeLastToken,
            boolean[] seenTokens,
            int topK,
            float topP,
            float temperature,
            float repPenalty,
            Random rng) {
        int vocab = excludeLastToken ? (VOCAB_LOGITS - 1) : VOCAB_LOGITS;
        int k = (topK > 0 && topK < vocab) ? topK : Math.min(15, vocab);

        int[] topIdx = new int[k];
        float[] topVal = new float[k];
        Arrays.fill(topVal, -1e30f);

        for (int i = 0; i < vocab; i++) {
            float v = rawLogits[i];
            if (repPenalty != 1.0f && i < seenTokens.length && seenTokens[i]) {
                v = (v < 0.0f) ? (v * repPenalty) : (v / repPenalty);
            }
            if (v > topVal[k - 1]) {
                int pos = k - 1;
                while (pos > 0 && v > topVal[pos - 1]) {
                    topVal[pos] = topVal[pos - 1];
                    topIdx[pos] = topIdx[pos - 1];
                    pos--;
                }
                topVal[pos] = v;
                topIdx[pos] = i;
            }
        }

        float invTemp = 1.0f / Math.max(temperature, 1e-5f);
        float maxLogit = topVal[0] * invTemp;
        float sumProb = 0.0f;
        float[] probs = new float[k];
        for (int i = 0; i < k; i++) {
            probs[i] = (float) Math.exp(topVal[i] * invTemp - maxLogit);
            sumProb += probs[i];
        }
        for (int i = 0; i < k; i++) probs[i] /= sumProb;

        int activeK = k;
        if (topP < 1.0f) {
            float cum = 0.0f;
            float keptSum = 0.0f;
            for (int i = 0; i < k; i++) {
                cum += probs[i];
                keptSum += probs[i];
                if (cum > topP && i >= 0) {
                    activeK = i + 1;
                    break;
                }
            }
            if (keptSum > 0.0f) {
                for (int i = 0; i < activeK; i++) probs[i] /= keptSum;
            }
        }

        float r = rng.nextFloat();
        float acc = 0.0f;
        for (int i = 0; i < activeK; i++) {
            acc += probs[i];
            if (r <= acc) return topIdx[i];
        }
        return topIdx[0];
    }

    private static String readTextFile(File file) throws IOException {
        StringBuilder sb = new StringBuilder();
        try (BufferedReader br = new BufferedReader(new FileReader(file))) {
            String line;
            while ((line = br.readLine()) != null) sb.append(line);
        }
        return sb.toString();
    }

    public synchronized void close() {
        if (sessHifigan != null) {
            try { sessHifigan.close(); } catch (Throwable ignored) {}
            sessHifigan = null;
        }
        if (sessEncFlow != null) {
            try { sessEncFlow.close(); } catch (Throwable ignored) {}
            sessEncFlow = null;
        }
        if (sessT2s != null) {
            try { sessT2s.close(); } catch (Throwable ignored) {}
            sessT2s = null;
        }
        synchronized (pcmCache) {
            pcmCache.clear();
        }
        usingQnnNpu = false;
        backendSummary = "UNLOADED";
    }
}
