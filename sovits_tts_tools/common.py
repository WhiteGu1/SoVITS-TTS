"""
Shared utilities for SoVITS-TTS (Based on GPT-SoVITS v2Pro / v2ProPlus).

Designed to be 100% self-contained without bundling any original GPT-SoVITS files:
copy this project (or its contents) into your GPT-SoVITS directory to run directly
with GPT-SoVITS's bundled runtime/python.exe.
"""
import os
import re
import sys
import glob
import socket
import zipfile
import subprocess
from typing import Callable, Dict, List, Optional, Tuple

import numpy as np

if sys.platform == "win32":
    try:
        sys.stdout.reconfigure(encoding="utf-8", errors="replace")
        sys.stderr.reconfigure(encoding="utf-8", errors="replace")
    except Exception:
        pass

SPLITS = {"，", "。", "？", "！", ",", ".", "?", "!", "~", ":", "：", "—", "…"}
TOOL_DIR = os.path.dirname(os.path.abspath(__file__))
PROJECT_DIR = os.path.dirname(TOOL_DIR)


def is_gpt_sovits_root(path: Optional[str]) -> bool:
    if not path or not os.path.isdir(path):
        return False
    return (
        os.path.isdir(os.path.join(path, "GPT_SoVITS"))
        and os.path.isfile(os.path.join(path, "GPT_SoVITS", "module", "models.py"))
    )


def find_gpt_sovits_root(explicit_path: Optional[str] = None) -> str:
    """
    Auto-locate the parent GPT-SoVITS directory whether the user:
      - Copied SoVITS-TTS contents directly into GPT-SoVITS root, OR
      - Placed the SoVITS-TTS folder inside GPT-SoVITS/, OR
      - Passed --gpt-sovits-dir / set GPT_SOVITS_DIR env var.
    """
    candidates = [
        explicit_path,
        os.environ.get("GPT_SOVITS_DIR"),
        os.getcwd(),
        PROJECT_DIR,
        os.path.dirname(PROJECT_DIR),
        os.path.dirname(os.path.dirname(PROJECT_DIR)),
    ]
    for c in candidates:
        if c and is_gpt_sovits_root(c):
            return os.path.abspath(c)
    raise FileNotFoundError(
        "未检测到 GPT-SoVITS 主目录！\n"
        "请将本工具复制到 GPT-SoVITS v2Pro 根目录（或作为子文件夹放进 GPT-SoVITS 目录内）后再运行，"
        "或通过环境变量 GPT_SOVITS_DIR / 参数 --gpt-sovits-dir 指定 GPT-SoVITS 路径。"
    )


def ensure_gpt_sovits_syspath(gpt_root: str) -> str:
    gpt_root = os.path.abspath(gpt_root)
    gsv_pkg = os.path.join(gpt_root, "GPT_SoVITS")
    if gsv_pkg not in sys.path:
        sys.path.insert(0, gsv_pkg)
    if gpt_root not in sys.path:
        sys.path.insert(0, gpt_root)
    return gpt_root


def find_python_exe(gpt_root: str) -> str:
    rt_py = os.path.join(gpt_root, "runtime", "python.exe")
    if os.path.isfile(rt_py):
        return rt_py
    return sys.executable


def find_adb_exe() -> Optional[str]:
    candidates = [
        os.path.join(PROJECT_DIR, "mobile_release", "adb", "adb.exe"),
        os.path.join(os.path.dirname(PROJECT_DIR), "mobile_release", "adb", "adb.exe"),
        os.path.join(PROJECT_DIR, "toolkit", "adb", "adb.exe"),
    ]
    for p in candidates:
        if os.path.isfile(p):
            return p
    # Fallback to PATH
    for d in os.environ.get("PATH", "").split(os.pathsep):
        exe = os.path.join(d, "adb.exe" if sys.platform == "win32" else "adb")
        if os.path.isfile(exe):
            return exe
    return None


def find_release_apk() -> Optional[str]:
    candidates = [
        os.path.join(PROJECT_DIR, "mobile_release", "SoVITS-TTS.apk"),
        os.path.join(PROJECT_DIR, "android", "app", "build", "outputs", "apk", "debug", "app-debug.apk"),
    ]
    for p in candidates:
        if os.path.isfile(p):
            return p
    return None


def sanitize_model_name(raw: str) -> str:
    cleaned = re.sub(r"[^a-zA-Z0-9_\-\u4e00-\u9fff]", "_", (raw or "").strip())
    cleaned = re.sub(r"_+", "_", cleaned).strip("_")
    return cleaned or "custom_voice"


def infer_default_model_name(gpt_path: str, sovits_path: str) -> str:
    for p in (gpt_path, sovits_path):
        if not p:
            continue
        stem = os.path.splitext(os.path.basename(p))[0]
        # Strip typical GPT-SoVITS epoch/step suffixes like -e8, _e6_s402
        stem = re.sub(r"([-_]e\d+(_s\d+)?)$", "", stem, flags=re.IGNORECASE)
        if stem:
            return sanitize_model_name(stem)
    return "my_voice"


def scan_weights(gpt_root: str) -> Tuple[List[str], List[str]]:
    """Scan GPT_weights_v2Pro* and SoVITS_weights_v2Pro* for compatible models."""
    gpt_files = []
    for sub in ("GPT_weights_v2Pro", "GPT_weights_v2ProPlus"):
        d = os.path.join(gpt_root, sub)
        if os.path.isdir(d):
            for f in sorted(glob.glob(os.path.join(d, "*.ckpt"))):
                gpt_files.append(os.path.relpath(f, gpt_root).replace("\\", "/"))

    sovits_files = []
    for sub in ("SoVITS_weights_v2Pro", "SoVITS_weights_v2ProPlus"):
        d = os.path.join(gpt_root, sub)
        if os.path.isdir(d):
            for f in sorted(glob.glob(os.path.join(d, "*.pth"))):
                sovits_files.append(os.path.relpath(f, gpt_root).replace("\\", "/"))

    return gpt_files, sovits_files


def detect_sovits_version_from_dict(dict_s2: dict, requested: str = "auto") -> str:
    if requested in ("v2Pro", "v2ProPlus"):
        return requested
    w = dict_s2.get("weight", {})
    # Check v2Pro/v2ProPlus signature (sv_emb + ge_to512 exist only on v2Pro / v2ProPlus)
    has_sv = any(k.startswith("sv_emb.") for k in w.keys())
    has_dec = "dec.conv_pre.weight" in w
    if not has_dec:
        raise ValueError(
            "不支持的 SoVITS 权重格式（疑似 v3/v4 DiT 模型或损坏文件）。"
            "手机端 NPU 引擎当前仅支持 GPT-SoVITS v2Pro 与 v2ProPlus 模型。"
        )
    if not has_sv:
        raise ValueError(
            "检测到旧版 v1/v2（非 v2Pro）SoVITS 权重。手机端 NPU 引擎目前适配 v2Pro 与 v2ProPlus，"
            "请在 GPT-SoVITS WebUI 中切换版本为 v2Pro 或 v2ProPlus 重新训练。"
        )
    ch = int(w["dec.conv_pre.weight"].shape[0])
    if ch >= 768:
        return "v2ProPlus"
    return "v2Pro"


def verify_real_pyopenjtalk(gpt_root: str) -> str:
    import pyopenjtalk

    path = getattr(pyopenjtalk, "__file__", "")
    test = pyopenjtalk.g2p("こんにちは")
    if "w a" not in test and "ch i" not in test:
        raise RuntimeError(
            f"当前 Python 加载了异常的 pyopenjtalk ({path})！\n"
            f"请务必使用 GPT-SoVITS 自带环境运行：{os.path.join(gpt_root, 'runtime', 'python.exe')}"
        )
    return path


def get_lan_ip() -> str:
    try:
        s = socket.socket(socket.AF_INET, socket.SOCK_DGRAM)
        s.connect(("8.8.8.8", 80))
        ip = s.getsockname()[0]
        s.close()
        return ip
    except Exception:
        return "127.0.0.1"


def resolve_path(gpt_root: str, p: str) -> str:
    if not p:
        return ""
    if os.path.isabs(p) and os.path.exists(p):
        return p
    cand = os.path.join(gpt_root, p)
    if os.path.exists(cand):
        return cand
    return p


def get_zh_symbol_ids(gpt_root: str) -> List[int]:
    ensure_gpt_sovits_syspath(gpt_root)
    from GPT_SoVITS import text as text_mod

    sym_map = text_mod._symbol_to_id_v2
    return [
        sid
        for s, sid in sym_map.items()
        if (len(s) >= 2 and s[-1] in "12345" and s[:-1].isalpha() and s[0].islower())
        or s in ("zh", "ch", "sh", "c", "z", "s", "r", "j", "q", "x", "er")
    ]


def build_fullband_pure_sovits(
    gpt_root: str,
    user_sovits_path: str,
    out_pth_path: str,
    base_blend: float = 0.25,
    restore_zh_emb: bool = True,
) -> Tuple[str, str]:
    """
    Lightweight (zero-training, ~6s) Anti-Hoarseness Pure-Studio Full-Band Fusion:
    Blends `(1 - base_blend) * user_sovits + base_blend * pretrained_s2Gv2Pro(Plus)`
    and restores 75% of pretrained Mandarin tonal phoneme embeddings so high-pitched
    characters don't suffer <350 Hz vocal fry on Mandarin Tone 3/4/neutral clause endings.
    Returns (out_pth_path, detected_version).
    """
    import torch

    ensure_gpt_sovits_syspath(gpt_root)
    from GPT_SoVITS.process_ckpt import load_sovits_new

    user_abs = resolve_path(gpt_root, user_sovits_path)
    dict_user = load_sovits_new(user_abs)
    ver = detect_sovits_version_from_dict(dict_user, "auto")

    pre_rel = (
        "GPT_SoVITS/pretrained_models/v2Pro/s2Gv2ProPlus.pth"
        if ver == "v2ProPlus"
        else "GPT_SoVITS/pretrained_models/v2Pro/s2Gv2Pro.pth"
    )
    pre_abs = os.path.join(gpt_root, pre_rel)
    if not os.path.isfile(pre_abs):
        raise FileNotFoundError(f"未找到底模 {pre_abs}，无法执行全频段防沙哑融合。")

    dict_pre = load_sovits_new(pre_abs)
    u_sd = dict_user["weight"]
    p_sd = dict_pre["weight"]
    alpha = max(0.0, min(0.50, float(base_blend)))

    merged = {}
    for k, uv in u_sd.items():
        if k in p_sd and torch.is_tensor(uv) and uv.is_floating_point() and uv.shape == p_sd[k].shape:
            val = uv.float() * (1.0 - alpha) + p_sd[k].float() * alpha
            merged[k] = val.to(torch.float16)
        else:
            merged[k] = uv

    if restore_zh_emb and "enc_p.text_embedding.weight" in merged and "enc_p.text_embedding.weight" in p_sd:
        te = merged["enc_p.text_embedding.weight"].float()
        pre_te = p_sd["enc_p.text_embedding.weight"].float()
        for sid in get_zh_symbol_ids(gpt_root):
            if sid < te.shape[0] and sid < pre_te.shape[0]:
                te[sid] = 0.75 * pre_te[sid] + 0.25 * te[sid]
        merged["enc_p.text_embedding.weight"] = te.to(torch.float16)

    os.makedirs(os.path.dirname(os.path.abspath(out_pth_path)), exist_ok=True)
    torch.save(
        {
            "weight": merged,
            "config": dict_user["config"],
            "info": f"sovits_tts_fullband_{ver}_blend{int(alpha*100)}",
        },
        out_pth_path,
    )
    return out_pth_path, ver


def measure_clauses_hnr(wav: np.ndarray, sr: int = 32000):
    """Measure clause-final 220ms F0, voiced ratio, and HNR (dB) to detect vocal fry/hoarseness."""
    import librosa

    w16 = librosa.resample(wav, orig_sr=sr, target_sr=16000) if sr != 16000 else wav
    hop = 160
    win = 640
    rms = librosa.feature.rms(y=w16, frame_length=win, hop_length=hop, center=True)[0]
    if len(rms) < 15:
        return [], -10.0, 0.0, -10.0
    p85 = float(np.percentile(rms, 85))
    thr = max(0.006, p85 * 0.10)
    act = rms > thr

    clauses = []
    i, n = 0, len(act)
    while i < n:
        if not act[i]:
            i += 1
            continue
        j = i
        while j < n:
            if act[j]:
                j += 1
            else:
                k = j
                while k < n and not act[k]:
                    k += 1
                if k - j < 7 and k < n:
                    j = k
                else:
                    break
        if j - i >= 16:
            clauses.append((i, j))
        i = j

    if not clauses:
        return [], -10.0, 0.0, -10.0

    f0 = librosa.yin(w16, fmin=110, fmax=780, sr=16000, frame_length=1024, hop_length=hop, center=True)

    def seg_hnr(seg16):
        vals = []
        for s in range(0, max(0, len(seg16) - 640), 160):
            fr = seg16[s : s + 640]
            fr = fr - np.mean(fr)
            if float(np.sum(fr * fr)) < 1e-6:
                continue
            w = fr * np.hanning(640)
            ac = np.correlate(w, w, mode="full")[639:]
            if ac[0] <= 1e-9:
                continue
            rmax = float(np.max(ac[22 : min(133, len(ac))])) / float(ac[0])
            rmax = min(0.995, max(0.005, rmax))
            vals.append(10.0 * np.log10(rmax / (1.0 - rmax)))
        return float(np.mean(vals)) if vals else -10.0

    out = []
    for ci, (s_f, e_f) in enumerate(clauses):
        end_len = min(22, max(10, (e_f - s_f) // 2))
        mid_e = max(s_f + 3, e_f - end_len)
        v_cnt, active_cnt = 0, 0
        f0s = []
        for fi in range(mid_e, e_f):
            st = max(0, fi * hop - 320)
            ed = min(len(w16), st + 640)
            if ed - st < 400:
                continue
            fr = w16[st:ed] - np.mean(w16[st:ed])
            if np.sqrt(np.mean(fr * fr)) < thr * 0.75:
                continue
            active_cnt += 1
            ac = np.correlate(fr, fr, mode="full")[len(fr) - 1 :]
            r = float(np.max(ac[22 : min(135, len(ac))])) / (float(ac[0]) + 1e-9)
            if r >= 0.43 and 120 < f0[fi] < 750:
                v_cnt += 1
                f0s.append(float(f0[fi]))
        evr = v_cnt / max(1, active_cnt)
        ehnr = seg_hnr(w16[mid_e * hop : e_f * hop])
        out.append(
            {
                "c": ci + 1,
                "end_f0": round(float(np.mean(f0s)), 0) if f0s else None,
                "end_vr": round(evr, 2),
                "end_hnr": round(ehnr, 1),
            }
        )

    min_hnr = min(c["end_hnr"] for c in out)
    min_vr = min(c["end_vr"] for c in out)
    mean_hnr = float(np.mean([c["end_hnr"] for c in out]))
    return out, min_hnr, min_vr, mean_hnr


def trim_and_condition_clean_speech(wav: np.ndarray, sr: int = 32000, target_rms: float = 0.116):
    """Trim dead leading/trailing silence & pre-onset breath without damaging voiced clause tails."""
    import librosa

    wav = wav.astype(np.float32)
    wav = wav - float(np.mean(wav))
    hop = int(sr * 0.010)
    win = int(sr * 0.030)
    if len(wav) < sr * 0.8:
        return None
    rms = librosa.feature.rms(y=wav, frame_length=win, hop_length=hop, center=True)[0]
    p90 = float(np.percentile(rms, 90))
    if p90 < 0.015:
        return None
    onset_idx = np.where(rms > max(0.008, p90 * 0.12))[0]
    tail_idx = np.where(rms > max(0.0035, p90 * 0.04))[0]
    if len(onset_idx) < 10 or len(tail_idx) < 10:
        return None

    s_samp = max(0, int(onset_idx[0]) * hop - int(0.030 * sr))
    e_samp = min(len(wav), int(tail_idx[-1]) * hop + int(0.075 * sr))
    if e_samp - s_samp < int(0.9 * sr):
        return None
    out = wav[s_samp:e_samp].copy()

    fi = min(int(0.020 * sr), len(out) // 8)
    fo = min(int(0.025 * sr), len(out) // 8)
    if fi > 0:
        out[:fi] *= 0.5 - 0.5 * np.cos(np.linspace(0, np.pi, fi, dtype=np.float32))
    if fo > 0:
        out[-fo:] *= (0.5 - 0.5 * np.cos(np.linspace(0, np.pi, fo, dtype=np.float32)))[::-1]

    act_rms = float(np.sqrt(np.mean(out ** 2)))
    if act_rms > 0.005:
        out *= target_rms / act_rms
    mx = float(np.max(np.abs(out)))
    if mx > 0.93:
        out *= 0.93 / mx
    return out


def auto_transcribe_ref_audio(gpt_root: str, audio_path: str, lang_hint: str = "auto") -> Tuple[str, str]:
    """
    Auto-transcribe a 3-10s reference audio using bundled faster-whisper-large-v3-turbo
    (falls back to FunASR Paraformer for Chinese if Whisper folder is absent).
    Returns (transcript_text, detected_lang_code in {'ja','zh','en'}).
    """
    import librosa
    import torch

    abs_audio = resolve_path(gpt_root, audio_path)
    if not os.path.isfile(abs_audio):
        raise FileNotFoundError(f"找不到参考音频: {abs_audio}")

    whisper_dir = os.path.join(gpt_root, "tools", "asr", "models", "faster-whisper-large-v3-turbo")
    if os.path.isdir(whisper_dir):
        from faster_whisper import WhisperModel

        dev = "cuda" if torch.cuda.is_available() else "cpu"
        ctype = "float16" if dev == "cuda" else "int8"
        wm = WhisperModel(whisper_dir, device=dev, compute_type=ctype)
        w16, _ = librosa.load(abs_audio, sr=16000, mono=True)
        lang_arg = None if lang_hint == "auto" else lang_hint
        iprompt = "以下是普通话简体中文。" if lang_arg == "zh" else None
        segs, info = wm.transcribe(w16, language=lang_arg, beam_size=3, initial_prompt=iprompt)
        text = "".join(s.text for s in segs).strip()
        det_lang = getattr(info, "language", "ja") or "ja"
        if det_lang not in ("ja", "zh", "en"):
            det_lang = "zh" if re.search(r"[\u4e00-\u9fff]", text) and not re.search(r"[\u3040-\u30ff]", text) else "ja"
        del wm
        if torch.cuda.is_available():
            torch.cuda.empty_cache()
        return text, det_lang

    # Fallback: bundled FunASR Paraformer (Mandarin)
    para_dir = os.path.join(
        gpt_root, "tools", "asr", "models", "speech_paraformer-large_asr_nat-zh-cn-16k-common-vocab8404-pytorch"
    )
    if os.path.isdir(para_dir):
        from funasr import AutoModel

        model = AutoModel(model=para_dir, disable_update=True)
        res = model.generate(input=abs_audio)
        text = (res[0].get("text", "") if res else "").strip()
        return text, "zh"

    raise RuntimeError(
        "未在 tools/asr/models/ 中找到 faster-whisper-large-v3-turbo 或 Paraformer 模型，请手动输入参考文本。"
    )


def package_npu_zip(npu_dir: str, model_name: str, zip_out_path: Optional[str] = None) -> str:
    """Pack exported onnx_npu directory into a single phone-ready `<model_name>_npu.zip`."""
    req_files = (
        "t2s_int8.onnx",
        "vits_enc_flow.onnx",
        "hifigan_dec.onnx",
        "prompts_and_tables.bin",
        "metadata.json",
        "symbols_v2.json",
    )
    for fn in req_files:
        fp = os.path.join(npu_dir, fn)
        if not os.path.isfile(fp):
            raise FileNotFoundError(f"打包失败，缺少文件: {fp}")

    if not zip_out_path:
        zip_out_path = os.path.join(os.path.dirname(npu_dir), f"{model_name}_npu.zip")

    # Use ZIP_STORED for large binary weights/ONNX files so phone unzipping takes <1.5 seconds!
    with zipfile.ZipFile(zip_out_path, "w", compression=zipfile.ZIP_STORED) as zf:
        for fn in req_files:
            zf.write(os.path.join(npu_dir, fn), arcname=f"{model_name}/onnx_npu/{fn}")
    return zip_out_path


def list_adb_devices() -> List[str]:
    adb = find_adb_exe()
    if not adb:
        return []
    try:
        r = subprocess.run([adb, "devices"], capture_output=True, text=True, timeout=8)
        devs = []
        for line in r.stdout.splitlines()[1:]:
            parts = line.strip().split()
            if len(parts) >= 2 and parts[1] == "device":
                devs.append(parts[0])
        return devs
    except Exception:
        return []


def adb_install_apk(apk_path: Optional[str] = None, device: Optional[str] = None) -> str:
    adb = find_adb_exe()
    if not adb:
        raise FileNotFoundError("未找到 adb.exe（检查 mobile_release/adb/adb.exe）。")
    apk = apk_path or find_release_apk()
    if not apk or not os.path.isfile(apk):
        raise FileNotFoundError("未找到 SoVITS-TTS.apk（检查 mobile_release/SoVITS-TTS.apk）。")
    devs = list_adb_devices()
    if not devs:
        raise RuntimeError("未检测到已连接并授权的 Android 手机。请开启 USB 调试或使用免数据线 ZIP 导入！")
    dev = device or devs[0]
    r = subprocess.run([adb, "-s", dev, "install", "-r", apk], capture_output=True, text=True, encoding="utf-8", errors="replace")
    if r.returncode != 0:
        raise RuntimeError(f"APK 安装失败（部分小米/OPPO 机型需开启「USB 安装」或直接用手机下载安装）:\n{r.stdout}\n{r.stderr}")
    return f"✅ 已安装 {os.path.basename(apk)} 到设备 {dev}"


def adb_push_npu_dir(npu_dir: str, model_name: str, device: Optional[str] = None, progress_cb: Optional[Callable] = None) -> str:
    adb = find_adb_exe()
    if not adb:
        raise FileNotFoundError("未找到 adb.exe。")
    devs = list_adb_devices()
    if not devs:
        raise RuntimeError("未检测到已连接并授权的 Android 手机。")
    dev = device or devs[0]
    stage_dir = f"/sdcard/Download/_sovitstts_stage_{model_name}"
    remote_dir = f"/sdcard/Android/data/com.example.simpletts/files/models/{model_name}/onnx_npu"
    cache_glob = f"/sdcard/Android/data/com.example.simpletts/cache/qnn_ctx_v1/{model_name}_*"

    subprocess.run([adb, "-s", dev, "shell", f'mkdir -p "{stage_dir}" "{remote_dir}"'], check=True)
    req_files = (
        "t2s_int8.onnx",
        "vits_enc_flow.onnx",
        "hifigan_dec.onnx",
        "prompts_and_tables.bin",
        "metadata.json",
        "symbols_v2.json",
    )
    for i, fn in enumerate(req_files):
        if progress_cb:
            progress_cb(0.85 + 0.14 * (i / len(req_files)), f"正在推送 {fn} 到手机 ({i+1}/{len(req_files)})...")
        subprocess.run([adb, "-s", dev, "push", os.path.join(npu_dir, fn), f"{stage_dir}/{fn}"], check=True)
        subprocess.run([adb, "-s", dev, "shell", f'mv -f "{stage_dir}/{fn}" "{remote_dir}/{fn}"'], check=True)
    subprocess.run([adb, "-s", dev, "shell", f'rm -rf "{stage_dir}" {cache_glob} && chmod -R 777 "{remote_dir}"'], check=True)
    return f"✅ 已推送模型「{model_name}」到 {dev} 并清理旧 NPU 编译缓存"
