package com.example.simpletts;

import android.content.Context;
import android.content.SharedPreferences;
import android.media.AudioFormat;
import android.os.PowerManager;
import android.speech.tts.SynthesisCallback;
import android.speech.tts.SynthesisRequest;
import android.speech.tts.TextToSpeech;
import android.speech.tts.TextToSpeechService;
import android.speech.tts.Voice;
import android.util.Log;

import java.io.File;
import java.io.FileWriter;
import java.text.SimpleDateFormat;
import java.util.ArrayList;
import java.util.Collections;
import java.util.Date;
import java.util.List;
import java.util.Locale;
import java.util.Set;
import java.util.concurrent.atomic.AtomicBoolean;

/**
 * SimpleTTSService - System-level Android TextToSpeechService powered by local GPT-SoVITS.
 *
 * Improvements:
 *  - Auto-reloads model when user switches models in MainActivity (no force-stop needed).
 *  - Supports Japanese, Chinese, English, and mixed-language text with streaming playback.
 *  - Honors system TTS speech rate and cancels cleanly on onStop().
 *  - Exposes standard voices for ja-JP, zh-CN, en-US so Android Settings & reader apps work seamlessly.
 */
public class SimpleTTSService extends TextToSpeechService {

    private static final String TAG = "SimpleTTSService";
    public static final String PREFS_NAME = "tts_config";
    public static final String KEY_MODEL_PATH = "model_path";
    public static final String KEY_LANG_MODE = "lang_mode";
    public static final String KEY_SPEED = "speech_speed";
    public static final String KEY_MIGRATED_GOLD = "migrated_v3_1_gold";
    public static final String DEFAULT_MODEL_NAME = "";

    private static final int SAMPLE_RATE = GPTSoVITSInference.SAMPLE_RATE;

    // Shared inference engine instance across Service and MainActivity in same process
    private static final Object ENGINE_LOCK = new Object();
    private static GPTSoVITSInference sharedInference;

    private final AtomicBoolean stopRequested = new AtomicBoolean(false);

    public static GPTSoVITSInference getSharedInference() {
        synchronized (ENGINE_LOCK) {
            if (sharedInference == null) {
                sharedInference = new GPTSoVITSInference();
            }
            return sharedInference;
        }
    }

    public static boolean isValidModelDir(File dir) {
        if (dir == null || !dir.exists()) return false;
        return new File(dir, "hifigan_dec.onnx").exists()
            || new File(dir, "gpt_sovits_model.pt").exists();
    }

    /**
     * Resolve model directory given a model name (e.g. "miyako_gold") or absolute path.
     * Automatically prioritizes "onnx_npu/" (QNN HTP NPU streaming) over "torchscript/".
     */
    public static File resolveModelDirectory(Context context, String modelNameOrPath) {
        if (modelNameOrPath == null || modelNameOrPath.trim().isEmpty()) {
            modelNameOrPath = DEFAULT_MODEL_NAME;
        }
        String trimmed = modelNameOrPath.trim();
        File externalFilesDir = context.getExternalFilesDir(null);
        File candidate;

        if (trimmed.startsWith("/")) {
            candidate = new File(trimmed);
        } else {
            File npuDir = new File(externalFilesDir, "models/" + trimmed + "/onnx_npu");
            if (isValidModelDir(npuDir)) {
                return npuDir;
            }
            candidate = new File(externalFilesDir, "models/" + trimmed + "/torchscript");
            if (!candidate.exists()) {
                candidate = new File(externalFilesDir, "models/" + trimmed);
            }
        }

        if (candidate.exists() && !isValidModelDir(candidate)) {
            File subNpu = new File(candidate, "onnx_npu");
            if (isValidModelDir(subNpu)) return subNpu;
            File subTs = new File(candidate, "torchscript");
            if (isValidModelDir(subTs)) return subTs;
        }
        return candidate;
    }

    /** Scan installed models under getExternalFilesDir(null)/models/ */
    public static List<String> discoverInstalledModels(Context context) {
        List<String> names = new ArrayList<>();
        File externalFilesDir = context.getExternalFilesDir(null);
        if (externalFilesDir == null) return names;
        File modelsRoot = new File(externalFilesDir, "models");
        File[] children = modelsRoot.listFiles();
        if (children == null) return names;

        for (File child : children) {
            if (!child.isDirectory()) continue;
            if (isValidModelDir(child)
                    || isValidModelDir(new File(child, "onnx_npu"))
                    || isValidModelDir(new File(child, "torchscript"))) {
                names.add(child.getName());
            }
        }
        Collections.sort(names, (a, b) -> {
            boolean aGold = a.endsWith("_gold");
            boolean bGold = b.endsWith("_gold");
            if (aGold != bGold) return aGold ? -1 : 1;
            return a.compareTo(b);
        });
        return names;
    }

    /** Returns the effective configured model name, auto-selecting the first installed model if none saved. */
    public static String getEffectiveConfiguredModel(Context context) {
        SharedPreferences prefs = context.getSharedPreferences(PREFS_NAME, Context.MODE_PRIVATE);
        String configured = prefs.getString(KEY_MODEL_PATH, DEFAULT_MODEL_NAME);
        List<String> installed = discoverInstalledModels(context);

        if (installed.isEmpty()) {
            return configured != null ? configured : "";
        }

        if (configured == null || configured.trim().isEmpty()
                || (!configured.startsWith("/") && !installed.contains(configured))) {
            configured = installed.get(0);
            prefs.edit()
                .putString(KEY_MODEL_PATH, configured)
                .putBoolean(KEY_MIGRATED_GOLD, true)
                .apply();
        }
        return configured;
    }

    /** Safely unload the shared inference engine if it currently holds files for targetModelName. */
    public static void unloadModelIfMatches(String targetModelName) {
        synchronized (ENGINE_LOCK) {
            if (sharedInference != null && sharedInference.isLoaded()) {
                String curName = sharedInference.getLoadedModelName();
                String curDir = sharedInference.getLoadedModelDir();
                if (targetModelName == null || targetModelName.isEmpty()
                        || targetModelName.equals(curName)
                        || (curDir != null && curDir.contains("/models/" + targetModelName + "/"))) {
                    sharedInference.unload();
                }
            }
        }
    }

    /** Remove cached Hexagon HTP compiled context binaries for a given model name so updates recompile cleanly. */
    public static void clearQnnCacheForModel(Context context, String modelName) {
        if (context == null || modelName == null || modelName.isEmpty()) return;
        File[] cacheBases = new File[]{context.getExternalCacheDir(), context.getCacheDir()};
        for (File base : cacheBases) {
            if (base == null) continue;
            File ctxDir = new File(base, "qnn_ctx_v1");
            File[] files = ctxDir.listFiles();
            if (files == null) continue;
            String prefix = modelName + "_";
            for (File f : files) {
                if (f.getName().startsWith(prefix)) {
                    try { f.delete(); } catch (Exception ignored) {}
                }
            }
        }
    }

    /** Ensure the currently selected model in SharedPreferences is loaded. */
    public static boolean ensureModelLoaded(Context context) {
        SharedPreferences prefs = context.getSharedPreferences(PREFS_NAME, Context.MODE_PRIVATE);
        String configured = getEffectiveConfiguredModel(context);

        File modelDir = resolveModelDirectory(context, configured);
        // If configured default doesn't exist, auto-fallback to first installed model
        if (!isValidModelDir(modelDir)) {
            List<String> installed = discoverInstalledModels(context);
            if (!installed.isEmpty()) {
                configured = installed.get(0);
                modelDir = resolveModelDirectory(context, configured);
                prefs.edit().putString(KEY_MODEL_PATH, configured).apply();
            }
        }

        if (!isValidModelDir(modelDir)) {
            Log.w(TAG, "Model file not found in: " + modelDir.getAbsolutePath());
            return false;
        }

        GPTSoVITSInference engine = getSharedInference();
        String targetPath = modelDir.getAbsolutePath();
        if (engine.isLoaded() && targetPath.equals(engine.getLoadedModelDir())) {
            return true;
        }
        return engine.load(targetPath, context);
    }

    @Override
    public void onCreate() {
        super.onCreate();
        writeDebugLog("SimpleTTSService onCreate");
        // Preload in background so onCreate never blocks binder startup
        new Thread(() -> {
            boolean ok = ensureModelLoaded(this);
            writeDebugLog("Background model preload result: " + ok);
        }, "SimpleTTS-Preload").start();
    }

    @Override
    public void onDestroy() {
        writeDebugLog("SimpleTTSService onDestroy");
        stopRequested.set(true);
        super.onDestroy();
    }

    // ========== Android TTS Framework Interface ==========

    @Override
    public int onIsLanguageAvailable(String lang, String country, String variant) {
        if (lang == null) return TextToSpeech.LANG_NOT_SUPPORTED;
        String l = lang.toLowerCase(Locale.ROOT);
        if (l.startsWith("ja") || l.startsWith("jpn")
                || l.startsWith("zh") || l.startsWith("zho") || l.startsWith("cmn")
                || l.startsWith("en") || l.startsWith("eng")) {
            return TextToSpeech.LANG_COUNTRY_AVAILABLE;
        }
        // Accept other locales gracefully via auto frontend
        return TextToSpeech.LANG_AVAILABLE;
    }

    @Override
    public String[] onGetLanguage() {
        return new String[]{"jpn", "JPN", ""};
    }

    @Override
    public int onLoadLanguage(String lang, String country, String variant) {
        return onIsLanguageAvailable(lang, country, variant);
    }

    @Override
    public List<Voice> onGetVoices() {
        List<Voice> voices = new ArrayList<>();
        Set<String> features = Collections.emptySet();
        voices.add(new Voice("ja-JP-gptsovits", Locale.JAPAN, Voice.QUALITY_HIGH, Voice.LATENCY_NORMAL, false, features));
        voices.add(new Voice("zh-CN-gptsovits", Locale.SIMPLIFIED_CHINESE, Voice.QUALITY_HIGH, Voice.LATENCY_NORMAL, false, features));
        voices.add(new Voice("en-US-gptsovits", Locale.US, Voice.QUALITY_HIGH, Voice.LATENCY_NORMAL, false, features));
        return voices;
    }

    @Override
    public String onGetDefaultVoiceNameFor(String lang, String country, String variant) {
        if (lang == null) return "ja-JP-gptsovits";
        String l = lang.toLowerCase(Locale.ROOT);
        if (l.startsWith("zh") || l.startsWith("zho") || l.startsWith("cmn")) return "zh-CN-gptsovits";
        if (l.startsWith("en") || l.startsWith("eng")) return "en-US-gptsovits";
        return "ja-JP-gptsovits";
    }

    @Override
    public int onIsValidVoiceName(String voiceName) {
        return TextToSpeech.SUCCESS;
    }

    @Override
    public int onLoadVoice(String voiceName) {
        return TextToSpeech.SUCCESS;
    }

    @Override
    public void onStop() {
        Log.d(TAG, "onStop requested");
        stopRequested.set(true);
    }

    // ========== Core Synthesis ==========

    @Override
    public void onSynthesizeText(SynthesisRequest request, SynthesisCallback callback) {
        if (request == null || callback == null) return;
        stopRequested.set(false);

        String text = request.getCharSequenceText() != null
            ? request.getCharSequenceText().toString().trim()
            : "";
        if (text.isEmpty()) {
            callback.start(SAMPLE_RATE, AudioFormat.ENCODING_PCM_16BIT, 1);
            callback.done();
            return;
        }

        SharedPreferences prefs = getSharedPreferences(PREFS_NAME, Context.MODE_PRIVATE);
        String langPref = prefs.getString(KEY_LANG_MODE, "auto");
        float prefSpeed = prefs.getFloat(KEY_SPEED, 1.0f);

        // Combine Android TTS speech rate (100 = normal) with user preference
        int reqRate = request.getSpeechRate();
        float rateScale = (reqRate > 0) ? (reqRate / 100.0f) : 1.0f;
        float effectiveSpeed = Math.max(0.65f, Math.min(1.60f, prefSpeed * rateScale));

        writeDebugLog("onSynthesizeText: langPref=" + langPref + " reqLang=" + request.getLanguage()
            + " speed=" + effectiveSpeed + " text=\"" + text + "\"");

        if (!ensureModelLoaded(this)) {
            writeDebugLog("ERROR: Model not loaded; returning TTS error");
            callback.error(TextToSpeech.ERROR_NOT_INSTALLED_YET);
            return;
        }

        GPTSoVITSInference engine = getSharedInference();
        PowerManager pm = (PowerManager) getSystemService(Context.POWER_SERVICE);
        PowerManager.WakeLock wakeLock = (pm != null)
            ? pm.newWakeLock(PowerManager.PARTIAL_WAKE_LOCK, "SimpleTTS::SynthWakeLock")
            : null;
        if (wakeLock != null) {
            wakeLock.setReferenceCounted(false);
            wakeLock.acquire(180_000L);
        }
        try {
            callback.start(SAMPLE_RATE, AudioFormat.ENCODING_PCM_16BIT, 1);

            boolean ok = engine.synthesizeStreaming(
                text,
                langPref,
                effectiveSpeed,
                stopRequested,
                (pcmChunk, idx, total) -> {
                    if (stopRequested.get()) return;
                    int chunkSize = 4096;
                    int offset = 0;
                    while (offset < pcmChunk.length && !stopRequested.get()) {
                        int len = Math.min(chunkSize, pcmChunk.length - offset);
                        callback.audioAvailable(pcmChunk, offset, len);
                        offset += len;
                    }
                }
            );

            if (stopRequested.get()) {
                callback.done();
            } else if (ok) {
                callback.done();
            } else {
                callback.error();
            }
        } catch (Exception e) {
            Log.e(TAG, "Synthesis callback failed: " + e.getMessage(), e);
            writeDebugLog("ERROR in onSynthesizeText: " + e.getMessage());
            callback.error();
        } finally {
            if (wakeLock != null && wakeLock.isHeld()) {
                try { wakeLock.release(); } catch (Exception ignored) {}
            }
        }
    }

    private void writeDebugLog(String msg) {
        Log.d(TAG, msg);
        try {
            File ext = getExternalFilesDir(null);
            File logFile = ext != null
                ? new File(ext, "debug.log")
                : new File("/sdcard/Android/data/com.example.simpletts/files/debug.log");
            try (FileWriter fw = new FileWriter(logFile, true)) {
                fw.write(new SimpleDateFormat("MM-dd HH:mm:ss", Locale.ROOT).format(new Date()) + " " + msg + "\n");
            }
        } catch (Exception ignored) {}
    }
}
