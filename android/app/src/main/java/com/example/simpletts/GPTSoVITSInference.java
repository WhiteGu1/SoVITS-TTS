package com.example.simpletts;

import android.content.Context;
import android.content.res.AssetManager;
import android.util.Log;

import org.json.JSONObject;

import java.io.BufferedReader;
import java.io.ByteArrayOutputStream;
import java.io.File;
import java.io.FileOutputStream;
import java.io.FileReader;
import java.io.FileWriter;
import java.io.IOException;
import java.nio.ByteBuffer;
import java.nio.ByteOrder;
import java.text.SimpleDateFormat;
import java.util.Date;
import java.util.HashMap;
import java.util.Iterator;
import java.util.List;
import java.util.Locale;
import java.util.Map;
import java.util.concurrent.atomic.AtomicBoolean;

/**
 * SoVITS TTS Android Offline Inference Engine (ONNX Runtime Mobile + Qualcomm QNN HTP NPU).
 *
 * Features:
 *  - v3_onnx_npu format: heterogeneous ARMv9 INT8 streaming GPT + Qualcomm Hexagon HTP NPU
 *    static 4D HiFi-GAN vocoder (with automatic XNNPACK/CPU fallback on non-Snapdragon devices).
 *  - Full offline multilingual G2P (Japanese 269k, Chinese 72k + tone sandhi, English 124k).
 *  - Intra-sentence streaming synthesis + punctuation breath pauses + instant cancellation.
 */
public class GPTSoVITSInference {
    private static final String TAG = "GPTSoVITS";

    public static final int SAMPLE_RATE = 32000;
    private static final int CLAUSE_PAUSE_SAMPLES = (int) (SAMPLE_RATE * 0.07f);   // 70ms crisp breath on comma split
    private static final int SENTENCE_PAUSE_SAMPLES = (int) (SAMPLE_RATE * 0.16f); // 160ms natural pause on period split

    public interface AudioChunkCallback {
        void onChunk(byte[] pcm16Bytes, int sentenceIndex, int totalSentences);
    }

    // ONNX Runtime + Qualcomm QNN HTP NPU streaming engine (v3_onnx_npu)
    private OrtnpuEngine ortnpuEngine;
    private boolean isOnnxNpuV3 = false;
    private volatile long lastTtfaMs = 0L;
    private Context appContext = null;

    // Shared offline multilingual frontend (kept across model switches to avoid reloading 465k dicts)
    private TextFrontend frontend;

    // Model state
    private String loadedModelDir = null;
    private String loadedModelName = "";
    private String loadedModelVersion = "";
    private volatile boolean loaded = false;
    private File logDir = null;

    // ==================== Model Loading ====================

    public synchronized boolean load(String modelDir, Context context) {
        if (context != null) {
            appContext = context.getApplicationContext();
            logDir = context.getExternalFilesDir(null);
        }
        AssetManager assets = context != null ? context.getAssets() : null;
        return load(modelDir, assets);
    }

    public synchronized boolean load(String modelDir, AssetManager assets) {
        if (modelDir == null || modelDir.isEmpty()) {
            writeDebugLog("ERROR: empty modelDir");
            return false;
        }
        if (loaded && modelDir.equals(loadedModelDir)) {
            return true;
        }
        if (loaded) {
            writeDebugLog("Switching model from " + loadedModelDir + " -> " + modelDir);
            unloadModelOnly();
        }

        long t0 = System.currentTimeMillis();
        Log.i(TAG, "Loading model from: " + modelDir);
        writeDebugLog("load() start: " + modelDir);

        try {
            // 1. Initialize shared offline G2P frontend once
            if (frontend == null) {
                long g0 = System.currentTimeMillis();
                G2PAssetLoader assetLoader = assets != null
                    ? name -> assets.open("g2p/" + name)
                    : null;
                frontend = new TextFrontend(assetLoader);
                writeDebugLog(String.format(Locale.ROOT,
                    "Frontend loaded in %dms (sym=%d, ja=%d, zhChar=%d, zhPhrase=%d, en=%d)",
                    System.currentTimeMillis() - g0,
                    frontend.getSymbolCount(),
                    frontend.getJapaneseG2P().getDictSize(),
                    frontend.getChineseG2P().getCharDictSize(),
                    frontend.getChineseG2P().getPhraseDictSize(),
                    frontend.getEnglishG2P().getDictSize()));
            }

            // 2. Override symbols if model directory ships its own symbols_v2.json
            File symFile = new File(modelDir, "symbols_v2.json");
            if (symFile.exists()) {
                Map<String, Integer> extSyms = new HashMap<>(1024);
                JSONObject json = new JSONObject(readFile(symFile));
                for (Iterator<String> it = json.keys(); it.hasNext(); ) {
                    String k = it.next();
                    extSyms.put(k, json.getInt(k));
                }
                frontend.overrideSymbols(extSyms);
                writeDebugLog("Loaded symbols_v2.json from model dir: " + extSyms.size());
            }

            // 3. Load Qualcomm QNN HTP NPU + Intra-Sentence Streaming Engine (v3_onnx_npu)
            File hifiganOnnx = new File(modelDir, "hifigan_dec.onnx");
            if (!hifiganOnnx.exists()) {
                writeDebugLog("ERROR: hifigan_dec.onnx not found in " + modelDir
                    + " (please re-export model to v3_onnx_npu .zip format)");
                return false;
            }

            isOnnxNpuV3 = true;
            ortnpuEngine = new OrtnpuEngine(this::writeDebugLog);
            if (!ortnpuEngine.load(new File(modelDir), appContext)) {
                unloadModelOnly();
                return false;
            }
            loadedModelName = ortnpuEngine.getModelName();
            loadedModelVersion = ortnpuEngine.getModelVersion();
            loadedModelDir = modelDir;
            loaded = true;
            writeDebugLog("Model READY: " + loadedModelName + " (v3_onnx_npu / "
                + ortnpuEngine.getBackendSummary() + ") total=" + (System.currentTimeMillis() - t0) + "ms");
            return true;

        } catch (Exception e) {
            Log.e(TAG, "Model loading failed: " + e.getMessage(), e);
            writeDebugLog("ERROR in load(): " + e.getClass().getSimpleName() + ": " + e.getMessage());
            unloadModelOnly();
            return false;
        }
    }

    public boolean isLoaded() { return loaded; }
    public String getLoadedModelDir() { return loadedModelDir; }
    public String getLoadedModelName() { return loadedModelName; }
    public String getLoadedModelVersion() { return loadedModelVersion; }
    public boolean isStreamlinedV2() { return true; }
    public boolean isOnnxNpuV3() { return isOnnxNpuV3; }
    public long getLastTtfaMs() { return lastTtfaMs; }
    public String getBackendSummary() {
        if (isOnnxNpuV3 && ortnpuEngine != null) {
            return ortnpuEngine.getBackendSummary();
        }
        return "UNLOADED";
    }

    // ==================== Streaming & Full Synthesis ====================

    private static boolean endsWithClauseBreak(String s) {
        if (s == null) return false;
        String t = s.trim();
        if (t.isEmpty()) return false;
        char c = t.charAt(t.length() - 1);
        return "，、；,;：:".indexOf(c) >= 0;
    }

    public boolean synthesizeStreaming(
            String text,
            String langHint,
            float speed,
            AtomicBoolean stopFlag,
            AudioChunkCallback callback) {
        if (!loaded || frontend == null || ortnpuEngine == null) {
            writeDebugLog("synthesizeStreaming called while not loaded");
            return false;
        }
        if (text == null || text.trim().isEmpty()) {
            return true;
        }

        float clampedSpeed = Math.max(0.65f, Math.min(1.60f, speed));
        List<String> sentences = frontend.splitSentences(text);
        if (sentences.isEmpty()) return true;

        int total = sentences.size();
        writeDebugLog("synthesizeStreaming: sentences=" + total
            + " lang=" + langHint + " speed=" + clampedSpeed + " mode=v3_onnx_npu text=\"" + text + "\"");

        byte[] clausePausePcm = new byte[CLAUSE_PAUSE_SAMPLES * 2];
        byte[] sentencePausePcm = new byte[SENTENCE_PAUSE_SAMPLES * 2];

        long reqStartMs = System.currentTimeMillis();
        AtomicBoolean recordFirstPacket = new AtomicBoolean(true);
        boolean anyOk = false;
        for (int i = 0; i < total; i++) {
            if (stopFlag != null && stopFlag.get()) {
                writeDebugLog("Cancelled before sentence " + i);
                break;
            }
            final int sentIdx = i;
            String sentence = sentences.get(i);
            long[] phoneIds = frontend.sentenceToPhoneIds(sentence, langHint);
            if (phoneIds.length == 0) continue;

            boolean sentOk = ortnpuEngine.synthesizeSentenceStreaming(
                sentence,
                phoneIds,
                clampedSpeed,
                reqStartMs,
                recordFirstPacket,
                stopFlag,
                (pcmPacket, isFirstOfSent) -> {
                    if (callback != null && (stopFlag == null || !stopFlag.get())) {
                        callback.onChunk(pcmPacket, sentIdx, total);
                    }
                }
            );
            if (sentOk) {
                anyOk = true;
                if (i < total - 1 && callback != null && (stopFlag == null || !stopFlag.get())) {
                    byte[] pause = endsWithClauseBreak(sentence) ? clausePausePcm : sentencePausePcm;
                    callback.onChunk(pause, i, total);
                }
            }
        }
        this.lastTtfaMs = ortnpuEngine.getLastTtfaMs();
        return anyOk;
    }

    /** Convenience method returning full PCM16 bytes for a text string. */
    public byte[] synthesize(String text) {
        return synthesize(text, "auto", 1.0f);
    }

    public byte[] synthesize(String text, String langHint, float speed) {
        ByteArrayOutputStream baos = new ByteArrayOutputStream();
        boolean ok = synthesizeStreaming(text, langHint, speed, null, (chunk, idx, total) -> {
            try {
                baos.write(chunk);
            } catch (IOException ignored) {}
        });
        return ok ? baos.toByteArray() : new byte[0];
    }

    /**
     * Synthesize text directly to a 32kHz 16-bit mono WAV file (for diagnostics / ADB self-test).
     */
    public boolean synthesizeToWavFile(String text, String langHint, float speed, File outWav) {
        byte[] pcm = synthesize(text, langHint, speed);
        if (pcm.length == 0) return false;
        try {
            writeWavFile(outWav, pcm, SAMPLE_RATE, 1, 16);
            return true;
        } catch (IOException e) {
            writeDebugLog("ERROR writing wav: " + e.getMessage());
            return false;
        }
    }

    public static void writeWavFile(File file, byte[] pcmData, int sampleRate, int channels, int bitsPerSample)
            throws IOException {
        File parent = file.getParentFile();
        if (parent != null && !parent.exists()) parent.mkdirs();
        int byteRate = sampleRate * channels * bitsPerSample / 8;
        int blockAlign = channels * bitsPerSample / 8;
        int dataSize = pcmData.length;
        int chunkSize = 36 + dataSize;

        ByteBuffer header = ByteBuffer.allocate(44).order(ByteOrder.LITTLE_ENDIAN);
        header.put(new byte[]{'R', 'I', 'F', 'F'});
        header.putInt(chunkSize);
        header.put(new byte[]{'W', 'A', 'V', 'E'});
        header.put(new byte[]{'f', 'm', 't', ' '});
        header.putInt(16);
        header.putShort((short) 1);
        header.putShort((short) channels);
        header.putInt(sampleRate);
        header.putInt(byteRate);
        header.putShort((short) blockAlign);
        header.putShort((short) bitsPerSample);
        header.put(new byte[]{'d', 'a', 't', 'a'});
        header.putInt(dataSize);

        try (FileOutputStream fos = new FileOutputStream(file)) {
            fos.write(header.array());
            fos.write(pcmData);
        }
    }

    // ==================== File Utilities & Cleanup ====================

    private static String readFile(File file) throws IOException {
        StringBuilder sb = new StringBuilder();
        try (BufferedReader br = new BufferedReader(new FileReader(file))) {
            String line;
            while ((line = br.readLine()) != null) sb.append(line);
        }
        return sb.toString();
    }

    private synchronized void unloadModelOnly() {
        if (ortnpuEngine != null) {
            try { ortnpuEngine.close(); } catch (Throwable ignored) {}
            ortnpuEngine = null;
        }
        isOnnxNpuV3 = false;
        loadedModelDir = null;
        loaded = false;
    }

    public synchronized void unload() {
        unloadModelOnly();
    }

    private void writeDebugLog(String msg) {
        Log.d(TAG, msg);
        try {
            File target = (logDir != null)
                ? new File(logDir, "debug.log")
                : new File("/sdcard/Android/data/com.example.simpletts/files/debug.log");
            File parent = target.getParentFile();
            if (parent != null && !parent.exists()) parent.mkdirs();
            try (FileWriter fw = new FileWriter(target, true)) {
                fw.write(new SimpleDateFormat("MM-dd HH:mm:ss", Locale.ROOT).format(new Date()) + " " + msg + "\n");
            }
        } catch (Exception ignored) {}
    }
}
