package com.example.simpletts;

import android.app.AlertDialog;
import android.content.Intent;
import android.content.SharedPreferences;
import android.database.Cursor;
import android.net.Uri;
import android.os.Bundle;
import android.provider.OpenableColumns;
import android.speech.tts.TextToSpeech;
import android.speech.tts.UtteranceProgressListener;
import android.view.View;
import android.widget.AdapterView;
import android.widget.ArrayAdapter;
import android.widget.Button;
import android.widget.EditText;
import android.widget.SeekBar;
import android.widget.Spinner;
import android.widget.TextView;
import android.widget.Toast;

import androidx.activity.result.ActivityResultLauncher;
import androidx.activity.result.contract.ActivityResultContracts;
import androidx.appcompat.app.AppCompatActivity;

import org.json.JSONObject;

import java.io.BufferedInputStream;
import java.io.BufferedOutputStream;
import java.io.BufferedReader;
import java.io.File;
import java.io.FileInputStream;
import java.io.FileOutputStream;
import java.io.FileReader;
import java.io.FileWriter;
import java.io.InputStream;
import java.util.ArrayList;
import java.util.List;
import java.util.Locale;
import java.util.concurrent.atomic.AtomicBoolean;
import java.util.zip.ZipEntry;
import java.util.zip.ZipInputStream;

public class MainActivity extends AppCompatActivity {

    private static final String TAG = "MainActivity";
    private static final String EMPTY_MODEL_PLACEHOLDER = "（尚未导入模型，请点击下方导入 .zip）";
    private static final String[] REQUIRED_NPU_FILES = new String[]{
        "t2s_int8.onnx",
        "vits_enc_flow.onnx",
        "hifigan_dec.onnx",
        "prompts_and_tables.bin",
        "metadata.json",
        "symbols_v2.json"
    };

    private TextToSpeech tts;
    private Spinner spinnerModel;
    private Spinner spinnerLang;
    private EditText etModelPath;
    private EditText etTestText;
    private SeekBar seekSpeed;
    private TextView tvSpeedLabel;
    private TextView tvStatus;
    private TextView tvModelStatus;
    private Button btnRefreshModels;
    private Button btnImportZip;
    private Button btnDeleteModel;
    private Button btnLoadModel;
    private Button btnTest;
    private Button btnStop;
    private Button btnPresetJp;
    private Button btnPresetZh;
    private Button btnPresetMix;
    private Button btnSystemTtsSettings;

    private final List<String> discoveredModels = new ArrayList<>();
    private final String[] langCodes = new String[]{"auto", "ja", "zh", "en"};
    private final String[] langLabels = new String[]{"自动识别 (中/日/英)", "日语 (JA)", "中文 (ZH)", "英文 (EN)"};
    private boolean spinnerInitializing = true;
    private final AtomicBoolean importInProgress = new AtomicBoolean(false);

    private ActivityResultLauncher<Intent> zipPickerLauncher;

    @Override
    protected void onCreate(Bundle savedInstanceState) {
        super.onCreate(savedInstanceState);
        setContentView(R.layout.activity_main);

        zipPickerLauncher = registerForActivityResult(
            new ActivityResultContracts.StartActivityForResult(),
            result -> {
                if (result.getResultCode() == RESULT_OK && result.getData() != null) {
                    Uri uri = result.getData().getData();
                    if (uri != null) {
                        importModelZipFromUri(uri);
                    }
                }
            }
        );

        applyIntentModelOverride(getIntent());
        bindViews();
        loadPreferencesAndModels();
        setupListeners();
        initTtsEngine();
        handleAutoSelfTestIntent(getIntent());
    }

    @Override
    protected void onNewIntent(Intent intent) {
        super.onNewIntent(intent);
        applyIntentModelOverride(intent);
        handleAutoSelfTestIntent(intent);
    }

    private void applyIntentModelOverride(Intent intent) {
        if (intent != null && intent.hasExtra("auto_test_model")) {
            String m = intent.getStringExtra("auto_test_model");
            if (m != null && !m.trim().isEmpty()) {
                getSharedPreferences(SimpleTTSService.PREFS_NAME, MODE_PRIVATE)
                    .edit()
                    .putString(SimpleTTSService.KEY_MODEL_PATH, m.trim())
                    .putBoolean(SimpleTTSService.KEY_MIGRATED_GOLD, true)
                    .apply();
                if (etModelPath != null) {
                    etModelPath.setText(m.trim());
                }
            }
        }
    }

    private void bindViews() {
        spinnerModel = findViewById(R.id.spinnerModel);
        spinnerLang = findViewById(R.id.spinnerLang);
        etModelPath = findViewById(R.id.etModelPath);
        etTestText = findViewById(R.id.etTestText);
        seekSpeed = findViewById(R.id.seekSpeed);
        tvSpeedLabel = findViewById(R.id.tvSpeedLabel);
        tvStatus = findViewById(R.id.tvStatus);
        tvModelStatus = findViewById(R.id.tvModelStatus);
        btnRefreshModels = findViewById(R.id.btnRefreshModels);
        btnImportZip = findViewById(R.id.btnImportZip);
        btnDeleteModel = findViewById(R.id.btnDeleteModel);
        btnLoadModel = findViewById(R.id.btnLoadModel);
        btnTest = findViewById(R.id.btnTest);
        btnStop = findViewById(R.id.btnStop);
        btnPresetJp = findViewById(R.id.btnPresetJp);
        btnPresetZh = findViewById(R.id.btnPresetZh);
        btnPresetMix = findViewById(R.id.btnPresetMix);
        btnSystemTtsSettings = findViewById(R.id.btnSystemTtsSettings);
    }

    private void loadPreferencesAndModels() {
        SharedPreferences prefs = getSharedPreferences(SimpleTTSService.PREFS_NAME, MODE_PRIVATE);
        String savedModel = SimpleTTSService.getEffectiveConfiguredModel(this);
        String savedLang = prefs.getString(SimpleTTSService.KEY_LANG_MODE, "auto");
        float savedSpeed = prefs.getFloat(SimpleTTSService.KEY_SPEED, 1.0f);

        ArrayAdapter<String> langAdapter = new ArrayAdapter<>(
            this, android.R.layout.simple_spinner_dropdown_item, langLabels);
        spinnerLang.setAdapter(langAdapter);
        int langIdx = 0;
        for (int i = 0; i < langCodes.length; i++) {
            if (langCodes[i].equals(savedLang)) { langIdx = i; break; }
        }
        spinnerLang.setSelection(langIdx);

        int progress = Math.round((savedSpeed - 0.7f) * 100f);
        progress = Math.max(0, Math.min(80, progress));
        seekSpeed.setProgress(progress);
        tvSpeedLabel.setText(String.format(Locale.ROOT, "语速：%.2fx", 0.7f + progress / 100f));

        etModelPath.setText(savedModel);
        etTestText.setText("你好，今天天气真不错，我们一起去玩吧！");
        refreshModelList(savedModel);
    }

    private void refreshModelList(String preferredSelection) {
        spinnerInitializing = true;
        discoveredModels.clear();
        discoveredModels.addAll(SimpleTTSService.discoverInstalledModels(this));

        boolean hasModels = !discoveredModels.isEmpty();
        if (!hasModels) {
            discoveredModels.add(EMPTY_MODEL_PLACEHOLDER);
        }

        ArrayAdapter<String> adapter = new ArrayAdapter<>(
            this, android.R.layout.simple_spinner_dropdown_item, discoveredModels);
        spinnerModel.setAdapter(adapter);

        if (hasModels) {
            int sel = (preferredSelection != null) ? discoveredModels.indexOf(preferredSelection) : -1;
            if (sel < 0) sel = 0;
            spinnerModel.setSelection(sel);
            String active = discoveredModels.get(sel);
            etModelPath.setText(active);
            checkModelStatus(active);
        } else {
            spinnerModel.setSelection(0);
            etModelPath.setText("");
            checkModelStatus("");
        }
        spinnerInitializing = false;
    }

    private void setupListeners() {
        SharedPreferences prefs = getSharedPreferences(SimpleTTSService.PREFS_NAME, MODE_PRIVATE);

        spinnerModel.setOnItemSelectedListener(new AdapterView.OnItemSelectedListener() {
            @Override
            public void onItemSelected(AdapterView<?> parent, View view, int position, long id) {
                if (spinnerInitializing || position < 0 || position >= discoveredModels.size()) return;
                String selected = discoveredModels.get(position);
                if (EMPTY_MODEL_PLACEHOLDER.equals(selected)) return;
                etModelPath.setText(selected);
                checkModelStatus(selected);
                prefs.edit().putString(SimpleTTSService.KEY_MODEL_PATH, selected).apply();
                loadModelAsync(selected);
            }
            @Override
            public void onNothingSelected(AdapterView<?> parent) {}
        });

        spinnerLang.setOnItemSelectedListener(new AdapterView.OnItemSelectedListener() {
            @Override
            public void onItemSelected(AdapterView<?> parent, View view, int position, long id) {
                if (position >= 0 && position < langCodes.length) {
                    prefs.edit().putString(SimpleTTSService.KEY_LANG_MODE, langCodes[position]).apply();
                }
            }
            @Override
            public void onNothingSelected(AdapterView<?> parent) {}
        });

        seekSpeed.setOnSeekBarChangeListener(new SeekBar.OnSeekBarChangeListener() {
            @Override
            public void onProgressChanged(SeekBar seekBar, int progress, boolean fromUser) {
                float speed = 0.7f + progress / 100f;
                tvSpeedLabel.setText(String.format(Locale.ROOT, "语速：%.2fx", speed));
                if (fromUser) {
                    prefs.edit().putFloat(SimpleTTSService.KEY_SPEED, speed).apply();
                }
            }
            @Override public void onStartTrackingTouch(SeekBar seekBar) {}
            @Override public void onStopTrackingTouch(SeekBar seekBar) {}
        });

        btnRefreshModels.setOnClickListener(v -> {
            String cur = etModelPath.getText().toString().trim();
            refreshModelList(cur);
            int cnt = SimpleTTSService.discoverInstalledModels(this).size();
            Toast.makeText(this, "已刷新模型列表 (" + cnt + " 个)", Toast.LENGTH_SHORT).show();
        });

        btnImportZip.setOnClickListener(v -> {
            if (importInProgress.get()) {
                Toast.makeText(this, "正在导入模型包，请稍候...", Toast.LENGTH_SHORT).show();
                return;
            }
            Intent pick = new Intent(Intent.ACTION_OPEN_DOCUMENT);
            pick.addCategory(Intent.CATEGORY_OPENABLE);
            pick.setType("*/*");
            pick.putExtra(Intent.EXTRA_MIME_TYPES, new String[]{
                "application/zip",
                "application/x-zip-compressed",
                "application/octet-stream"
            });
            try {
                zipPickerLauncher.launch(pick);
            } catch (Exception e) {
                Toast.makeText(this, "无法打开系统文件选择器: " + e.getMessage(), Toast.LENGTH_LONG).show();
            }
        });

        btnDeleteModel.setOnClickListener(v -> confirmDeleteCurrentModel());

        btnLoadModel.setOnClickListener(v -> {
            String modelName = etModelPath.getText().toString().trim();
            if (modelName.isEmpty() || EMPTY_MODEL_PLACEHOLDER.equals(modelName)) {
                Toast.makeText(this, "请先点击「导入模型包 (.zip)」导入角色模型", Toast.LENGTH_SHORT).show();
                return;
            }
            prefs.edit().putString(SimpleTTSService.KEY_MODEL_PATH, modelName).apply();
            checkModelStatus(modelName);
            loadModelAsync(modelName);
        });

        btnPresetJp.setOnClickListener(v ->
            etTestText.setText("こんにちは、今日はいい天気ですね。一緒に遊びましょう！"));
        btnPresetZh.setOnClickListener(v ->
            etTestText.setText("你好，今天天气真不错，我们一起去玩吧！"));
        btnPresetMix.setOnClickListener(v ->
            etTestText.setText("欢迎使用SoVITS TTS手机本地离线语音引擎，支持中日英混合朗读！"));

        btnTest.setOnClickListener(v -> {
            String text = etTestText.getText().toString().trim();
            if (text.isEmpty()) text = "你好，今天天气真不错，我们一起去玩吧！";
            if (tts == null) {
                tvStatus.setText("状态：TTS 尚未初始化");
                return;
            }
            tvStatus.setText("状态：正在本地推理合成...");
            tts.speak(text, TextToSpeech.QUEUE_FLUSH, null, "test_" + System.currentTimeMillis());
        });

        btnStop.setOnClickListener(v -> {
            if (tts != null) tts.stop();
            tvStatus.setText("状态：已停止播放");
        });

        btnSystemTtsSettings.setOnClickListener(v -> {
            try {
                Intent intent = new Intent("com.android.settings.TTS_SETTINGS");
                intent.setFlags(Intent.FLAG_ACTIVITY_NEW_TASK);
                startActivity(intent);
            } catch (Exception e) {
                Toast.makeText(this, "请手动前往：系统设置 → 文本转语音 (TTS)", Toast.LENGTH_LONG).show();
            }
        });
    }

    private void confirmDeleteCurrentModel() {
        String target = etModelPath.getText().toString().trim();
        if (target.isEmpty() || EMPTY_MODEL_PLACEHOLDER.equals(target) || target.startsWith("/")) {
            Toast.makeText(this, "当前没有可删除的内置模型", Toast.LENGTH_SHORT).show();
            return;
        }
        File extDir = getExternalFilesDir(null);
        if (extDir == null) return;
        File modelRoot = new File(extDir, "models/" + target);
        if (!modelRoot.exists()) {
            Toast.makeText(this, "未找到模型目录: " + target, Toast.LENGTH_SHORT).show();
            return;
        }

        new AlertDialog.Builder(this)
            .setTitle("删除角色模型")
            .setMessage("确定要删除模型「" + target + "」及其 NPU 缓存吗？删除后可随时重新导入 .zip。")
            .setPositiveButton("删除", (dialog, which) -> {
                if (tts != null) tts.stop();
                SimpleTTSService.unloadModelIfMatches(target);
                SimpleTTSService.clearQnnCacheForModel(this, target);
                deleteRecursively(modelRoot);
                List<String> rem = SimpleTTSService.discoverInstalledModels(this);
                String next = rem.isEmpty() ? "" : rem.get(0);
                getSharedPreferences(SimpleTTSService.PREFS_NAME, MODE_PRIVATE)
                    .edit().putString(SimpleTTSService.KEY_MODEL_PATH, next).apply();
                refreshModelList(next);
                if (!next.isEmpty()) {
                    loadModelAsync(next);
                } else {
                    tvStatus.setText("状态：已删除模型，请点击「导入模型包 (.zip)」");
                }
                Toast.makeText(this, "已删除模型: " + target, Toast.LENGTH_SHORT).show();
            })
            .setNegativeButton("取消", null)
            .show();
    }

    private void initTtsEngine() {
        tvStatus.setText("状态：正在初始化本地 TTS 引擎...");
        tts = new TextToSpeech(this, status -> {
            if (status == TextToSpeech.SUCCESS) {
                tts.setLanguage(Locale.JAPANESE);
                tts.setOnUtteranceProgressListener(new UtteranceProgressListener() {
                    @Override
                    public void onStart(String utteranceId) {
                        runOnUiThread(() -> tvStatus.setText("状态：正在播报语音..."));
                    }
                    @Override
                    public void onDone(String utteranceId) {
                        runOnUiThread(() -> tvStatus.setText("状态：播放完成 (本地推理就绪)"));
                    }
                    @Override
                    public void onError(String utteranceId) {
                        runOnUiThread(() -> tvStatus.setText("状态：合成失败，请检查模型是否已导入"));
                    }
                });
                String cur = etModelPath.getText().toString().trim();
                if (!cur.isEmpty() && !EMPTY_MODEL_PLACEHOLDER.equals(cur)) {
                    loadModelAsync(cur);
                } else {
                    runOnUiThread(() -> tvStatus.setText("状态：引擎就绪，请点击「📦 导入模型包 (.zip)」导入角色"));
                }
            } else {
                runOnUiThread(() -> tvStatus.setText("状态：TTS 初始化失败 (code=" + status + ")"));
            }
        }, getPackageName());
    }

    private void loadModelAsync(String modelName) {
        if (modelName == null || modelName.trim().isEmpty() || EMPTY_MODEL_PLACEHOLDER.equals(modelName)) {
            runOnUiThread(() -> tvStatus.setText("状态：尚未导入模型，请点击「📦 导入模型包 (.zip)」"));
            return;
        }
        runOnUiThread(() -> tvStatus.setText("状态：正在加载模型 " + modelName + " (首次 NPU 编译约需 15–30 秒)..."));
        new Thread(() -> {
            long t0 = System.currentTimeMillis();
            boolean ok = SimpleTTSService.ensureModelLoaded(this);
            long dt = System.currentTimeMillis() - t0;
            GPTSoVITSInference eng = SimpleTTSService.getSharedInference();
            runOnUiThread(() -> {
                if (ok) {
                    tvStatus.setText(String.format(Locale.ROOT,
                        "状态：模型就绪 [%s] (%s, %.1fs)",
                        eng.getLoadedModelName(),
                        eng.getBackendSummary(),
                        dt / 1000f));
                } else {
                    tvStatus.setText("状态：模型加载失败，请重新导入完整模型包 (.zip)");
                }
                checkModelStatus(modelName);
            });
        }, "SoVITSTTS-LoadModel").start();
    }

    private void checkModelStatus(String modelName) {
        if (modelName == null || modelName.trim().isEmpty() || EMPTY_MODEL_PLACEHOLDER.equals(modelName)) {
            tvModelStatus.setText(
                "📦 尚未导入任何角色模型\n"
                + "请点击上方绿色按钮「📦 导入模型包 (.zip)」\n"
                + "选择从电脑端导出的 <角色名>_npu.zip 即可自动解压使用，全程免数据线/免 ADB！");
            tvModelStatus.setTextColor(0xFFFFC107);
            return;
        }

        File modelDir = SimpleTTSService.resolveModelDirectory(this, modelName);
        File npuDec = new File(modelDir, "hifigan_dec.onnx");
        File pt = new File(modelDir, "gpt_sovits_model.pt");
        File npuMeta = new File(modelDir, "metadata.json");
        File legacyMeta = new File(new File(modelDir, "precomputed"), "metadata.json");

        if (!npuDec.exists() && !pt.exists()) {
            tvModelStatus.setText("⚠️ 未找到有效模型文件\n请点击上方「📦 导入模型包 (.zip)」重新导入");
            tvModelStatus.setTextColor(0xFFFF6B6B);
            return;
        }

        StringBuilder sb = new StringBuilder();
        sb.append("目录: ").append(modelDir.getAbsolutePath()).append("\n");
        if (npuDec.exists()) {
            long totalBytes = npuDec.length()
                + new File(modelDir, "t2s_int8.onnx").length()
                + new File(modelDir, "vits_enc_flow.onnx").length()
                + new File(modelDir, "prompts_and_tables.bin").length();
            sb.append(String.format(Locale.ROOT, "✅ v3_onnx_npu 流式包 (%.1f MB)\n",
                totalBytes / (1024.0 * 1024.0)));
            GPTSoVITSInference eng = SimpleTTSService.getSharedInference();
            if (eng.isLoaded() && modelDir.getAbsolutePath().equals(eng.getLoadedModelDir())) {
                sb.append("⚡ 加速后端: ").append(eng.getBackendSummary()).append("\n");
            }
        } else {
            sb.append(String.format(Locale.ROOT, "✅ gpt_sovits_model.pt (%.1f MB)\n",
                pt.length() / (1024.0 * 1024.0)));
        }

        File activeMeta = npuMeta.exists() ? npuMeta : legacyMeta;
        if (activeMeta.exists()) {
            try {
                JSONObject obj = new JSONObject(readTextFile(activeMeta));
                String fmt = obj.optString("format", "legacy");
                String ver = obj.optString("version", "?");
                sb.append("✅ 格式: ").append(fmt).append(" (").append(ver).append(")\n");
            } catch (Exception ignored) {}
        }
        sb.append("✅ 内置离线词典: 日语(269k) + 中文(72k) + 英文(124k)");
        tvModelStatus.setText(sb.toString());
        tvModelStatus.setTextColor(0xFF4CAF50);
    }

    // ==================== Built-in Foolproof ZIP Model Importer (Zero ADB) ====================

    private void importModelZipFromUri(Uri uri) {
        if (!importInProgress.compareAndSet(false, true)) return;
        final String displayName = queryUriDisplayName(uri);
        runOnUiThread(() -> {
            btnImportZip.setEnabled(false);
            tvStatus.setText("状态：正在导入模型包 " + displayName + " ...");
        });

        new Thread(() -> {
            try (InputStream is = getContentResolver().openInputStream(uri)) {
                if (is == null) {
                    throw new IllegalStateException("无法读取所选文件流");
                }
                String importedName = extractAndInstallZipStream(is, displayName);
                runOnUiThread(() -> {
                    btnImportZip.setEnabled(true);
                    importInProgress.set(false);
                    getSharedPreferences(SimpleTTSService.PREFS_NAME, MODE_PRIVATE)
                        .edit()
                        .putString(SimpleTTSService.KEY_MODEL_PATH, importedName)
                        .putBoolean(SimpleTTSService.KEY_MIGRATED_GOLD, true)
                        .apply();
                    refreshModelList(importedName);
                    Toast.makeText(this, "✅ 导入成功：" + importedName, Toast.LENGTH_LONG).show();
                    loadModelAsync(importedName);
                });
            } catch (Throwable t) {
                runOnUiThread(() -> {
                    btnImportZip.setEnabled(true);
                    importInProgress.set(false);
                    tvStatus.setText("状态：模型包导入失败 - " + t.getMessage());
                    Toast.makeText(this, "导入失败: " + t.getMessage(), Toast.LENGTH_LONG).show();
                });
            }
        }, "SoVITSTTS-ZipImport").start();
    }

    /**
     * Extracts a model ZIP stream safely into staging, validates all required files, installs to
     * models/<modelName>/onnx_npu (or torchscript), clears stale NPU cache, and returns modelName.
     */
    private String extractAndInstallZipStream(InputStream rawStream, String sourceFileName) throws Exception {
        File extDir = getExternalFilesDir(null);
        if (extDir == null) {
            throw new IllegalStateException("手机外部应用存储不可用");
        }
        File modelsRoot = new File(extDir, "models");
        if (!modelsRoot.exists()) modelsRoot.mkdirs();

        File stagingDir = new File(modelsRoot, "_import_staging_" + System.currentTimeMillis());
        if (!stagingDir.mkdirs()) {
            throw new IllegalStateException("无法创建临时解压目录");
        }

        String canonicalStage = stagingDir.getCanonicalPath() + File.separator;
        byte[] buffer = new byte[65536];
        long totalBytes = 0;
        int fileCount = 0;
        long lastUiUpdate = 0;

        try {
            try (ZipInputStream zis = new ZipInputStream(new BufferedInputStream(rawStream, 65536))) {
                ZipEntry entry;
                while ((entry = zis.getNextEntry()) != null) {
                    String rawName = entry.getName().replace('\\', '/');
                    if (rawName.startsWith("/") || rawName.contains("..")) {
                        zis.closeEntry();
                        continue;
                    }
                    File outFile = new File(stagingDir, rawName);
                    String canonicalOut = outFile.getCanonicalPath();
                    if (!canonicalOut.startsWith(canonicalStage)) {
                        zis.closeEntry();
                        continue; // Zip Slip protection
                    }
                    if (entry.isDirectory()) {
                        outFile.mkdirs();
                    } else {
                        File parent = outFile.getParentFile();
                        if (parent != null && !parent.exists()) parent.mkdirs();
                        try (BufferedOutputStream bos = new BufferedOutputStream(new FileOutputStream(outFile), 65536)) {
                            int len;
                            while ((len = zis.read(buffer)) > 0) {
                                bos.write(buffer, 0, len);
                                totalBytes += len;
                                long now = System.currentTimeMillis();
                                if (now - lastUiUpdate >= 250) {
                                    lastUiUpdate = now;
                                    final double mb = totalBytes / (1024.0 * 1024.0);
                                    final int fc = fileCount + 1;
                                    runOnUiThread(() -> tvStatus.setText(String.format(
                                        Locale.ROOT, "状态：正在解压模型包... %.1f MB (第 %d 个文件)", mb, fc)));
                                }
                            }
                        }
                        fileCount++;
                    }
                    zis.closeEntry();
                }
            }

            if (fileCount == 0) {
                throw new IllegalArgumentException("压缩包为空或不是有效的 .zip 文件");
            }

            // Locate onnx_npu directory (preferred) or legacy torchscript directory inside staging
            File foundNpuDir = findFileParentRecursive(stagingDir, "hifigan_dec.onnx");
            File foundTsDir = (foundNpuDir == null) ? findFileParentRecursive(stagingDir, "gpt_sovits_model.pt") : null;

            if (foundNpuDir == null && foundTsDir == null) {
                throw new IllegalArgumentException("压缩包内未找到 hifigan_dec.onnx（请确认是用本工具导出的 *_npu.zip）");
            }

            boolean isNpu = (foundNpuDir != null);
            File payloadDir = isNpu ? foundNpuDir : foundTsDir;

            if (isNpu) {
                for (String req : REQUIRED_NPU_FILES) {
                    File rf = new File(payloadDir, req);
                    if (!rf.exists() || rf.length() == 0) {
                        throw new IllegalArgumentException("模型包不完整，缺少文件: " + req);
                    }
                }
            }

            // Determine model name: metadata.json -> zip filename fallback
            String modelName = "";
            File metaFile = isNpu ? new File(payloadDir, "metadata.json") : new File(payloadDir, "precomputed/metadata.json");
            if (metaFile.exists()) {
                try {
                    JSONObject meta = new JSONObject(readTextFile(metaFile));
                    modelName = meta.optString("model_name", "").trim();
                } catch (Exception ignored) {}
            }
            if (modelName.isEmpty()) {
                modelName = stripZipSuffix(sourceFileName);
            }
            modelName = sanitizeModelName(modelName);

            // Unload if replacing currently loaded model, clear old files & old QNN cache
            SimpleTTSService.unloadModelIfMatches(modelName);
            SimpleTTSService.clearQnnCacheForModel(this, modelName);

            File destParent = new File(modelsRoot, modelName);
            File destTarget = new File(destParent, isNpu ? "onnx_npu" : "torchscript");
            if (destTarget.exists()) {
                deleteRecursively(destTarget);
            }
            if (!destParent.exists()) {
                destParent.mkdirs();
            }

            // Move payload directory into place (fallback to file-by-file copy if rename fails across mounts)
            if (!payloadDir.renameTo(destTarget)) {
                copyDirectoryRecursive(payloadDir, destTarget);
            }
            return modelName;
        } finally {
            deleteRecursively(stagingDir);
        }
    }

    private String queryUriDisplayName(Uri uri) {
        String fallback = "model_npu.zip";
        if (uri == null) return fallback;
        try (Cursor c = getContentResolver().query(uri, new String[]{OpenableColumns.DISPLAY_NAME}, null, null, null)) {
            if (c != null && c.moveToFirst()) {
                int idx = c.getColumnIndex(OpenableColumns.DISPLAY_NAME);
                if (idx >= 0) {
                    String n = c.getString(idx);
                    if (n != null && !n.trim().isEmpty()) return n.trim();
                }
            }
        } catch (Exception ignored) {}
        String last = uri.getLastPathSegment();
        return (last != null && !last.isEmpty()) ? last : fallback;
    }

    private static String stripZipSuffix(String name) {
        if (name == null) return "custom_voice";
        String base = name;
        int slash = Math.max(base.lastIndexOf('/'), base.lastIndexOf('\\'));
        if (slash >= 0) base = base.substring(slash + 1);
        if (base.toLowerCase(Locale.ROOT).endsWith(".zip")) {
            base = base.substring(0, base.length() - 4);
        }
        if (base.toLowerCase(Locale.ROOT).endsWith("_npu")) {
            base = base.substring(0, base.length() - 4);
        }
        return base.trim();
    }

    private static String sanitizeModelName(String raw) {
        if (raw == null) return "custom_voice";
        String cleaned = raw.replaceAll("[^a-zA-Z0-9_\\-\\u4e00-\\u9fff]", "_").replaceAll("_+", "_");
        cleaned = cleaned.replaceAll("^_+|_+$", "");
        return cleaned.isEmpty() ? "custom_voice" : cleaned;
    }

    private static File findFileParentRecursive(File dir, String targetFileName) {
        if (dir == null || !dir.isDirectory()) return null;
        File direct = new File(dir, targetFileName);
        if (direct.isFile()) return dir;
        File[] children = dir.listFiles();
        if (children == null) return null;
        for (File ch : children) {
            if (ch.isDirectory()) {
                File found = findFileParentRecursive(ch, targetFileName);
                if (found != null) return found;
            }
        }
        return null;
    }

    private static void copyDirectoryRecursive(File src, File dst) throws Exception {
        if (!dst.exists()) dst.mkdirs();
        File[] files = src.listFiles();
        if (files == null) return;
        byte[] buf = new byte[65536];
        for (File f : files) {
            File target = new File(dst, f.getName());
            if (f.isDirectory()) {
                copyDirectoryRecursive(f, target);
            } else {
                try (InputStream in = new BufferedInputStream(new FileInputStream(f), 65536);
                     BufferedOutputStream out = new BufferedOutputStream(new FileOutputStream(target), 65536)) {
                    int n;
                    while ((n = in.read(buf)) > 0) out.write(buf, 0, n);
                }
            }
        }
    }

    private static void deleteRecursively(File f) {
        if (f == null || !f.exists()) return;
        if (f.isDirectory()) {
            File[] children = f.listFiles();
            if (children != null) {
                for (File c : children) deleteRecursively(c);
            }
        }
        try { f.delete(); } catch (Exception ignored) {}
    }

    private static String readTextFile(File file) throws Exception {
        StringBuilder sb = new StringBuilder();
        try (BufferedReader br = new BufferedReader(new FileReader(file))) {
            String line;
            while ((line = br.readLine()) != null) sb.append(line);
        }
        return sb.toString();
    }

    /**
     * Automated ADB self-test & automated ZIP import verification hook:
     *   adb shell am start -n com.example.simpletts/.MainActivity \
     *       --es auto_import_zip "/sdcard/Download/my_char_npu.zip" \
     *       --es auto_test_text "你好，今天天气真不错！" \
     *       --es auto_test_out "self_test_zip.wav"
     */
    private void handleAutoSelfTestIntent(Intent intent) {
        if (intent == null) return;
        final String autoDeleteModel = intent.getStringExtra("auto_delete_model");
        if (autoDeleteModel != null && !autoDeleteModel.trim().isEmpty()) {
            String delTarget = autoDeleteModel.trim();
            SimpleTTSService.unloadModelIfMatches(delTarget);
            SimpleTTSService.clearQnnCacheForModel(this, delTarget);
            File extDir = getExternalFilesDir(null);
            if (extDir != null) {
                deleteRecursively(new File(extDir, "models/" + delTarget));
            }
            List<String> rem = SimpleTTSService.discoverInstalledModels(this);
            String next = rem.isEmpty() ? "" : rem.get(0);
            getSharedPreferences(SimpleTTSService.PREFS_NAME, MODE_PRIVATE)
                .edit().putString(SimpleTTSService.KEY_MODEL_PATH, next).apply();
            refreshModelList(next);
            return;
        }
        final String autoZipPath = intent.getStringExtra("auto_import_zip");
        final boolean hasTestText = intent.hasExtra("auto_test_text");
        if ((autoZipPath == null || autoZipPath.trim().isEmpty()) && !hasTestText) return;

        final String testText = intent.getStringExtra("auto_test_text");
        final String testModel = intent.getStringExtra("auto_test_model");
        final String testLang = intent.hasExtra("auto_test_lang") ? intent.getStringExtra("auto_test_lang") : "auto";
        final String outName = intent.hasExtra("auto_test_out") ? intent.getStringExtra("auto_test_out") : "self_test.wav";
        final float testSpeed = intent.getFloatExtra("auto_test_speed", 1.0f);

        new Thread(() -> {
            android.os.PowerManager pm = (android.os.PowerManager) getSystemService(POWER_SERVICE);
            android.os.PowerManager.WakeLock wl = (pm != null)
                ? pm.newWakeLock(android.os.PowerManager.PARTIAL_WAKE_LOCK, "SoVITSTTS::SelfTestWakeLock")
                : null;
            if (wl != null) {
                wl.setReferenceCounted(false);
                wl.acquire(180_000L);
            }
            try {
                File outDir = new File(getExternalFilesDir(null), "self_test");
                if (!outDir.exists()) outDir.mkdirs();

                String activeModel = testModel;
                String zipImportError = null;
                long zipImportMs = 0;

                if (autoZipPath != null && !autoZipPath.trim().isEmpty()) {
                    long z0 = System.currentTimeMillis();
                    try {
                        File zf = new File(autoZipPath.trim());
                        try (InputStream fis = new FileInputStream(zf)) {
                            activeModel = extractAndInstallZipStream(fis, zf.getName());
                        }
                        zipImportMs = System.currentTimeMillis() - z0;
                        final String imp = activeModel;
                        runOnUiThread(() -> refreshModelList(imp));
                    } catch (Throwable zErr) {
                        zipImportError = zErr.getClass().getSimpleName() + ": " + zErr.getMessage();
                        zipImportMs = System.currentTimeMillis() - z0;
                    }
                }

                if (activeModel != null && !activeModel.isEmpty()) {
                    getSharedPreferences(SimpleTTSService.PREFS_NAME, MODE_PRIVATE)
                        .edit()
                        .putString(SimpleTTSService.KEY_MODEL_PATH, activeModel)
                        .putBoolean(SimpleTTSService.KEY_MIGRATED_GOLD, true)
                        .apply();
                }

                long t0 = System.currentTimeMillis();
                boolean loaded = (zipImportError == null) && SimpleTTSService.ensureModelLoaded(this);
                long loadMs = System.currentTimeMillis() - t0;

                File wavFile = new File(outDir, outName);
                File reportFile = new File(outDir, outName + ".json");

                boolean synthOk = false;
                long synthMs = 0;
                if (loaded && hasTestText && testText != null && !testText.isEmpty()) {
                    long t1 = System.currentTimeMillis();
                    synthOk = SimpleTTSService.getSharedInference()
                        .synthesizeToWavFile(testText, testLang, testSpeed, wavFile);
                    synthMs = System.currentTimeMillis() - t1;
                }

                try {
                    GPTSoVITSInference eng = SimpleTTSService.getSharedInference();
                    JSONObject report = new JSONObject();
                    report.put("imported_model", activeModel != null ? activeModel : "");
                    report.put("zip_import_ms", zipImportMs);
                    if (zipImportError != null) report.put("zip_import_error", zipImportError);
                    report.put("loaded", loaded);
                    report.put("load_ms", loadMs);
                    report.put("synth_ok", synthOk);
                    report.put("synth_ms", synthMs);
                    report.put("ttfa_ms", eng.getLastTtfaMs());
                    report.put("backend", eng.getBackendSummary());
                    report.put("wav_path", wavFile.getAbsolutePath());
                    report.put("wav_bytes", wavFile.exists() ? wavFile.length() : 0);
                    report.put("text", testText != null ? testText : "");
                    try (FileWriter fw = new FileWriter(reportFile)) {
                        fw.write(report.toString(2));
                    }
                } catch (Exception ignored) {}
            } finally {
                if (wl != null && wl.isHeld()) {
                    try { wl.release(); } catch (Exception ignored) {}
                }
            }
        }, "SoVITSTTS-SelfTest").start();
    }

    @Override
    protected void onDestroy() {
        if (tts != null) tts.shutdown();
        super.onDestroy();
    }
}
