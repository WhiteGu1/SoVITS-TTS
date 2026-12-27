"""
SoVITS-TTS Foolproof WebUI (Based on GPT-SoVITS v2Pro / v2ProPlus).

Zero-command-line workflow for beginners:
  1. Auto-scans GPT (.ckpt) & SoVITS (.pth) weights inside your GPT-SoVITS folder
  2. Auto-transcribes reference audio with bundled Whisper / Paraformer
  3. 3 simple modes: Fast Export / Lightweight Anti-Hoarseness Blend / Full Bilingual De-Accent + Anti-Hoarseness
  4. Outputs phone-ready `<model>_npu.zip` + LAN direct download link (open on phone browser, ZERO ADB!)
  5. Optional one-click USB/Wi-Fi ADB APK install & model push
"""
import os
import sys
import glob
import time
import shutil
import traceback
import argparse

_THIS_DIR = os.path.dirname(os.path.abspath(__file__))
_PROJ_DIR = os.path.dirname(_THIS_DIR)
if _PROJ_DIR not in sys.path:
    sys.path.insert(0, _PROJ_DIR)

import gradio as gr
import torch

from sovits_tts_tools.common import (
    adb_install_apk,
    adb_push_npu_dir,
    auto_transcribe_ref_audio,
    find_gpt_sovits_root,
    find_release_apk,
    get_lan_ip,
    infer_default_model_name,
    list_adb_devices,
    package_npu_zip,
    resolve_path,
    sanitize_model_name,
    scan_weights,
)
from sovits_tts_tools.export_onnx_npu import export_model_to_npu

MODE_FAST = "⚡ 快速直转 NPU（约 1 分钟｜纯中文模型或仅需原语种）"
MODE_BLEND = "✨ 轻量防句尾沙哑融合 + 转 NPU（约 1 分钟｜免训练，推荐快速体验）"
MODE_ENHANCE = "🔥 一键去口音 + 去句尾沙哑全自动增强 + 转 NPU（推荐日语模型读中文｜需 N 卡约 8–12 分钟）"


def list_exported_zips(gpt_root: str):
    models_root = os.path.join(gpt_root, "android_models")
    items = []
    if not os.path.isdir(models_root):
        return items
    for name in sorted(os.listdir(models_root)):
        m_dir = os.path.join(models_root, name)
        npu_dir = os.path.join(m_dir, "onnx_npu")
        if not os.path.isfile(os.path.join(npu_dir, "hifigan_dec.onnx")):
            continue
        zp = os.path.join(m_dir, f"{name}_npu.zip")
        if not os.path.isfile(zp):
            try:
                package_npu_zip(npu_dir, name, zp)
            except Exception:
                zp = None
        sz_mb = round(os.path.getsize(zp) / 1048576.0, 1) if (zp and os.path.isfile(zp)) else 0.0
        items.append((name, npu_dir, zp, sz_mb))
    return items


def build_ui(gpt_root: str, server_port: int):
    lan_ip = get_lan_ip()
    apk_path = find_release_apk()
    gpu_info = (
        f"NVIDIA {torch.cuda.get_device_name(0)} ({torch.cuda.get_device_properties(0).total_memory / (1024**3):.1f} GB)"
        if torch.cuda.is_available()
        else "未检测到 CUDA GPU（支持快速直转与轻量防沙哑模式）"
    )
    gpt_list, sovits_list = scan_weights(gpt_root)

    def _status_banner():
        devs = list_adb_devices()
        dev_str = f"已连接 ADB 手机：`{', '.join(devs)}`" if devs else "未连接 USB/ADB 手机（推荐使用下方免数据线 `.zip` 导入）"
        return (
            f"**GPT-SoVITS 主目录**：`{gpt_root}`  \n"
            f"**计算设备**：{gpu_info}  \n"
            f"**手机局域网直连地址**（同一 Wi-Fi 下手机浏览器打开即可直接下载 APK 和模型 `.zip`）：`http://{lan_ip}:{server_port}`  \n"
            f"**ADB 状态**：{dev_str}"
        )

    def on_refresh_weights():
        g_l, s_l = scan_weights(gpt_root)
        return (
            gr.update(choices=g_l, value=g_l[0] if g_l else None),
            gr.update(choices=s_l, value=s_l[0] if s_l else None),
            _status_banner(),
            f"已刷新：发现 {len(g_l)} 个 v2Pro/v2ProPlus GPT 权重，{len(s_l)} 个 SoVITS 权重。",
        )

    def on_weight_change(g_path, s_path, cur_name):
        if cur_name and cur_name.strip():
            return cur_name
        return infer_default_model_name(g_path or "", s_path or "")

    def on_auto_transcribe(audio_file, lang_hint):
        if not audio_file:
            return "", lang_hint, "⚠️ 请先上传或选择一段 3–10 秒的干净参考音频。"
        try:
            txt, det_lang = auto_transcribe_ref_audio(gpt_root, audio_file, lang_hint or "auto")
            return txt, det_lang, f"✅ 自动识别完成（检测语种：{det_lang}），请核对文本无误后点击转换。"
        except Exception as e:
            return "", lang_hint, f"❌ 自动识别失败：{e}"

    def on_run_pipeline(
        model_name, gpt_ckpt, sovits_pth, ref_audio, ref_text, ref_lang,
        mode, push_after, ref_audio_zh, ref_text_zh, noise_scale, blend_ratio, logs_dir_opt,
        progress=gr.Progress(track_tqdm=False),
    ):
        logs = []

        def log_and_prog(frac, msg):
            ts = time.strftime("%H:%M:%S")
            logs.append(f"[{ts}] {msg}")
            try:
                progress(max(0.0, min(1.0, float(frac))), desc=msg)
            except Exception:
                pass

        try:
            if not gpt_ckpt or not sovits_pth:
                raise ValueError("请先在下拉框中选择 GPT (.ckpt) 与 SoVITS (.pth) 权重！")
            if not ref_audio:
                raise ValueError("请先上传一段 3–10 秒的参考音频！")
            if not ref_text or not ref_text.strip():
                raise ValueError("请先输入参考音频文本，或点击「🎙️ 自动识别参考文本」！")

            final_name = sanitize_model_name(model_name or infer_default_model_name(gpt_ckpt, sovits_pth))
            active_gpt = resolve_path(gpt_root, gpt_ckpt)
            active_sovits = resolve_path(gpt_root, sovits_pth)
            active_zh_audio = resolve_path(gpt_root, ref_audio_zh) if ref_audio_zh else None
            active_zh_text = (ref_text_zh or "").strip() or None

            before_zh, after_zh = None, None
            effective_blend = 0.0

            if mode == MODE_ENHANCE:
                from sovits_tts_tools.enhance_bilingual import enhance_bilingual_model

                log_and_prog(0.02, f"开始对「{final_name}」执行一键去口音 + 去句尾沙哑增强...")
                enh_res = enhance_bilingual_model(
                    model_name=final_name,
                    gpt_ckpt=active_gpt,
                    sovits_pth=active_sovits,
                    ref_audio=ref_audio,
                    ref_text=ref_text.strip(),
                    ref_lang=ref_lang,
                    base_blend=float(blend_ratio),
                    logs_dir=(logs_dir_opt.strip() if logs_dir_opt else None),
                    gpt_sovits_dir=gpt_root,
                    progress_cb=lambda f, m: log_and_prog(0.02 + f * 0.63, m),
                )
                active_gpt = enh_res["gpt_ckpt"]
                active_sovits = enh_res["sovits_pth"]
                active_zh_audio = enh_res["clean_zh_prompt"]
                active_zh_text = enh_res["clean_zh_text"]
                before_zh = enh_res["before_zh_wav"]
                after_zh = enh_res["after_zh_wav"]
                effective_blend = 0.0  # already blended cleanly inside enhance_bilingual_model
            elif mode == MODE_BLEND:
                effective_blend = float(blend_ratio)

            # Export to QNN HTP NPU streaming package + phone-ready ZIP
            exp_base = 0.66 if mode == MODE_ENHANCE else 0.05
            exp_span = 0.34 if mode == MODE_ENHANCE else 0.95
            exp_res = export_model_to_npu(
                model_name=final_name,
                gpt_ckpt=active_gpt,
                sovits_pth=active_sovits,
                ref_audio=ref_audio,
                ref_text=ref_text.strip(),
                ref_lang=ref_lang,
                ref_audio_zh=active_zh_audio,
                ref_text_zh=active_zh_text,
                noise_scale=float(noise_scale),
                blend_base=effective_blend,
                make_zip=True,
                push_adb=bool(push_after),
                gpt_sovits_dir=gpt_root,
                progress_cb=lambda f, m: log_and_prog(exp_base + f * exp_span, m),
            )

            log_and_prog(1.0, f"🎉 全部完成！手机免 ADB 导入包：{exp_res['zip_path']}")
            if exp_res.get("adb_msg"):
                logs.append(exp_res["adb_msg"])

            summary_md = (
                f"### 🎉 转换成功：`{exp_res['model_name']}` ({exp_res['version']})\n"
                f"- **模型包体积**：`{exp_res['size_mb']} MB` | **NPU 声码器保真度**：`SNR = {exp_res['snr_db']} dB`\n"
                f"- **免数据线导入方式**：用手机浏览器打开 `http://{lan_ip}:{server_port}` 下载下方 `.zip`（或发到手机微信/文件传输助手），打开 **SoVITS TTS** 点 **「📦 导入模型包 (.zip)」** 即可使用！\n"
                f"- **本地输出目录**：`{exp_res['out_dir']}`"
            )
            return (
                summary_md,
                "\n".join(logs),
                exp_res["verify_zh_wav"],
                exp_res["verify_ja_wav"],
                before_zh,
                after_zh,
                exp_res["zip_path"],
            )
        except Exception as e:
            err = f"❌ 执行失败：{e}\n\n{traceback.format_exc()}"
            logs.append(err)
            return f"### ❌ 转换失败\n{e}", "\n".join(logs), None, None, None, None, None

    def on_refresh_downloads():
        zips = list_exported_zips(gpt_root)
        names = [z[0] for z in zips]
        zip_files = [z[2] for z in zips if z[2]]
        info_lines = [f"- **{z[0]}**：`{z[3]} MB` (`{os.path.basename(z[2]) if z[2] else '未打包'}`)" for z in zips]
        md = "\n".join(info_lines) if info_lines else "尚未导出任何手机模型，请先在「🚀 一键转手机 NPU」页面转换一个角色模型。"
        return (
            gr.update(choices=names, value=names[0] if names else None),
            zip_files,
            md,
            _status_banner(),
        )

    def on_adb_install():
        try:
            return adb_install_apk(apk_path)
        except Exception as e:
            return f"❌ {e}"

    def on_adb_push_selected(selected_name):
        if not selected_name:
            return "⚠️ 请先在下拉框中选择一个已导出的模型。"
        try:
            npu_dir = os.path.join(gpt_root, "android_models", selected_name, "onnx_npu")
            return adb_push_npu_dir(npu_dir, selected_name)
        except Exception as e:
            return f"❌ {e}"

    with gr.Blocks(title="SoVITS TTS · 手机 NPU 一键导出工具", theme=gr.themes.Soft()) as demo:
        gr.Markdown(
            "# 🎙️ SoVITS TTS — 手机本地离线 NPU 模型一键导出工具\n"
            "> 基于开源项目 **GPT-SoVITS (v2Pro / v2ProPlus)** · 支持高通骁龙 Hexagon HTP NPU（7+ Gen 2 / 8 Gen 2 / 8 Gen 3 / 8 Elite）及全机型 CPU 自动回退"
        )
        status_md = gr.Markdown(_status_banner())

        with gr.Tabs():
            with gr.Tab("🚀 一键转手机 NPU"):
                with gr.Row():
                    with gr.Column(scale=5):
                        gr.Markdown("### ① 选择训练好的 GPT-SoVITS 模型")
                        with gr.Row():
                            dd_gpt = gr.Dropdown(
                                label="GPT 权重 (.ckpt)",
                                choices=gpt_list,
                                value=gpt_list[0] if gpt_list else None,
                                allow_custom_value=True,
                            )
                            dd_sovits = gr.Dropdown(
                                label="SoVITS 权重 (.pth，仅支持 v2Pro / v2ProPlus)",
                                choices=sovits_list,
                                value=sovits_list[0] if sovits_list else None,
                                allow_custom_value=True,
                            )
                        with gr.Row():
                            tb_name = gr.Textbox(
                                label="手机端显示的角色名称（英文/拼音/中文均可）",
                                placeholder="例如 my_character",
                                value=infer_default_model_name(
                                    gpt_list[0] if gpt_list else "",
                                    sovits_list[0] if sovits_list else "",
                                ),
                            )
                            btn_refresh = gr.Button("🔄 刷新权重列表", scale=0)

                        gr.Markdown("### ② 选择参考音频并识别文本（3–10 秒干净单人语音）")
                        aud_ref = gr.Audio(label="拖入或上传参考音频 (.wav / .flac / .mp3)", type="filepath")
                        with gr.Row():
                            dd_lang = gr.Dropdown(
                                label="参考音频语种",
                                choices=["ja", "zh", "en"],
                                value="ja",
                                scale=1,
                            )
                            btn_asr = gr.Button("🎙️ 自动识别参考文本", variant="secondary", scale=2)
                        tb_ref_text = gr.Textbox(
                            label="参考音频准确文本（可手动微调标点）",
                            placeholder="点击上方「自动识别参考文本」，或直接粘贴与音频完全一致的句子",
                            lines=2,
                        )
                        asr_msg = gr.Markdown("")

                        gr.Markdown("### ③ 选择转换与音质优化模式")
                        rd_mode = gr.Radio(
                            label="转换模式",
                            choices=[MODE_BLEND, MODE_FAST, MODE_ENHANCE],
                            value=MODE_BLEND,
                        )
                        cb_push = gr.Checkbox(
                            label="转换完成后，顺便通过 USB/ADB 自动推送到已连接的手机（不连线请保持取消勾选，用 .zip 导入更省事）",
                            value=False,
                        )

                        with gr.Accordion("⚙️ 高级选项（一般无需修改）", open=False):
                            aud_ref_zh = gr.Audio(label="可选：自定义中文第二参考音频（留空则自动处理）", type="filepath")
                            tb_ref_text_zh = gr.Textbox(label="可选：中文参考音频文本")
                            sl_noise = gr.Slider(0.10, 0.50, value=0.28, step=0.02, label="声学噪声强度 noise_scale（越低尾音越稳，推荐 0.28）")
                            sl_blend = gr.Slider(0.0, 0.45, value=0.25, step=0.05, label="全频段防沙哑底模融合比例（默认 0.25）")
                            tb_logs_dir = gr.Textbox(label="可选：原训练 logs/<实验名> 目录（留空自动匹配，用于全自动增强复用真实原声）")

                        btn_export = gr.Button("🚀 开始一键转换手机 NPU 模型", variant="primary", size="lg")

                    with gr.Column(scale=5):
                        gr.Markdown("### 📦 转换结果与试听验收")
                        out_summary = gr.Markdown("配置完左侧 3 步后，点击「开始一键转换」。")
                        out_zip = gr.File(label="📲 手机免 ADB 导入包 (*_npu.zip) — 点此下载或直接发给手机")
                        with gr.Row():
                            out_zh_wav = gr.Audio(label="导出后 NPU 流式试听（中文）", type="filepath")
                            out_ja_wav = gr.Audio(label="导出后 NPU 流式试听（日语）", type="filepath")
                        with gr.Row():
                            out_before_wav = gr.Audio(label="增强前对比（仅开启全自动增强时生成）", type="filepath")
                            out_after_wav = gr.Audio(label="增强后对比（仅开启全自动增强时生成）", type="filepath")
                        out_log = gr.Textbox(label="实时运行日志", lines=10, interactive=False)

            with gr.Tab("📱 手机下载 APK / 模型包 & ADB 工具"):
                gr.Markdown(
                    f"### 方式一：免数据线 / 免 USB 调试（强烈推荐给普通用户）\n"
                    f"1. 确保手机与电脑连在**同一个 Wi-Fi**，用手机浏览器打开：**`http://{lan_ip}:{server_port}`**\n"
                    f"2. 在下方直接点击下载 **`SoVITS-TTS.apk`** 并安装到手机。\n"
                    f"3. 点击下载任意角色 **`*_npu.zip`**，然后打开手机上的 **SoVITS TTS** → 点击 **「📦 导入模型包 (.zip)」** 选中刚下载的压缩包即可完成导入！"
                )
                with gr.Row():
                    apk_dl = gr.File(
                        label="📲 手机 App 安装包 (SoVITS-TTS.apk)",
                        value=apk_path if (apk_path and os.path.isfile(apk_path)) else None,
                    )
                    zips_init = list_exported_zips(gpt_root)
                    zip_dl_list = gr.File(
                        label="📦 已导出的手机 NPU 模型包 (*_npu.zip)",
                        value=[z[2] for z in zips_init if z[2]],
                        file_count="multiple",
                    )
                exported_md = gr.Markdown(
                    "\n".join(f"- **{z[0]}**：`{z[3]} MB`" for z in zips_init)
                    if zips_init else "尚未导出模型。"
                )

                gr.Markdown("### 方式二：USB / 无线 ADB 一键推送（可选）")
                with gr.Row():
                    dd_exported = gr.Dropdown(
                        label="选择已导出模型",
                        choices=[z[0] for z in zips_init],
                        value=zips_init[0][0] if zips_init else None,
                    )
                    btn_refresh_dl = gr.Button("🔄 刷新已导出模型与手机连接")
                with gr.Row():
                    btn_adb_apk = gr.Button("📲 通过 ADB 安装 SoVITS-TTS.apk")
                    btn_adb_push = gr.Button("📤 通过 ADB 推送选中模型到手机", variant="primary")
                adb_out = gr.Textbox(label="ADB 操作结果", lines=3, interactive=False)

            with gr.Tab("📖 新手指南 & 常见问题"):
                gr.Markdown(
                    """
### 新手 3 步把任意角色装进手机
1. **在原版 GPT-SoVITS WebUI 中训练好模型**（训练时版本选择 **`v2Pro`** 或 **`v2ProPlus`**）。
2. **在本工具中一键导出**：选择 `.ckpt` 和 `.pth` → 上传 3–10 秒干净参考音频并点「自动识别参考文本」→ 点击「开始一键转换」。
   - 如果是**日语角色用来读中文小说**，勾选 **「🔥 一键去口音 + 去句尾沙哑全自动增强」**，工具会自动完成去大佐口音与去句尾干涩，无需手动配置语料。
3. **导入手机使用**：手机安装 `SoVITS-TTS.apk`，将导出的 `<角色名>_npu.zip` 传到手机（微信/QQ/浏览器直下均可），在 App 内点 **「📦 导入模型包 (.zip)」**；再到系统「文本转语音 (TTS) 设置」将首选引擎选为 **`SoVITS TTS`**，即可供 Legado 阅读、讯飞有声等任何阅读器离线调用。

### 硬件兼容性说明
- **高通骁龙旗舰/次旗舰**（骁龙 7+ Gen 2 / 8 Gen 2 / 8 Gen 3 / 8 Elite 及以上）：首次加载模型自动在手机本地编译专属 Hexagon HTP NPU 缓存（约 15–30 秒），之后秒开、首包延迟约 `200–650 ms`、发热极低。
- **其他芯片**（天玑 / 麒麟 / 旧骁龙）：无需更换模型包，App 自动无缝回退到多核 XNNPACK CPU 流式推理。

### 开源声明
本项目（**SoVITS TTS**）基于开源语音合成项目 [GPT-SoVITS](https://github.com/RVC-Boss/GPT-SoVITS) 构建，本身不包含 GPT-SoVITS 原项目代码与预训练底模，请复制到 GPT-SoVITS v2Pro 目录中使用。
"""
                )

        btn_refresh.click(on_refresh_weights, outputs=[dd_gpt, dd_sovits, status_md, asr_msg])
        dd_gpt.change(on_weight_change, inputs=[dd_gpt, dd_sovits, tb_name], outputs=[tb_name])
        btn_asr.click(on_auto_transcribe, inputs=[aud_ref, dd_lang], outputs=[tb_ref_text, dd_lang, asr_msg])
        btn_export.click(
            on_run_pipeline,
            inputs=[
                tb_name, dd_gpt, dd_sovits, aud_ref, tb_ref_text, dd_lang,
                rd_mode, cb_push, aud_ref_zh, tb_ref_text_zh, sl_noise, sl_blend, tb_logs_dir,
            ],
            outputs=[out_summary, out_log, out_zh_wav, out_ja_wav, out_before_wav, out_after_wav, out_zip],
        )
        btn_refresh_dl.click(on_refresh_downloads, outputs=[dd_exported, zip_dl_list, exported_md, status_md])
        btn_adb_apk.click(on_adb_install, outputs=[adb_out])
        btn_adb_push.click(on_adb_push_selected, inputs=[dd_exported], outputs=[adb_out])

    return demo


def main():
    parser = argparse.ArgumentParser(description="SoVITS-TTS Foolproof Mobile NPU WebUI")
    parser.add_argument("--gpt-sovits-dir", type=str, default=None, help="GPT-SoVITS root directory (auto-detected if omitted)")
    parser.add_argument("--port", type=int, default=9888)
    parser.add_argument("--no-browser", action="store_true")
    args = parser.parse_args()

    gpt_root = find_gpt_sovits_root(args.gpt_sovits_dir)
    demo = build_ui(gpt_root, args.port)
    lan_ip = get_lan_ip()
    print("=" * 68)
    print(f"  SoVITS TTS WebUI 已启动！")
    print(f"  本机访问：http://127.0.0.1:{args.port}")
    print(f"  手机局域网下载访问：http://{lan_ip}:{args.port}")
    print("=" * 68, flush=True)

    demo.queue(max_size=4).launch(
        server_name="0.0.0.0",
        server_port=args.port,
        inbrowser=not args.no_browser,
        allowed_paths=[gpt_root, _PROJ_DIR],
        share=False,
    )


if __name__ == "__main__":
    main()
