"""
SoVITS-TTS Universal One-Click ONNX-NPU Exporter (v3_onnx_npu)
Based on GPT-SoVITS v2Pro / v2ProPlus.

Converts ANY GPT-SoVITS v2Pro or v2ProPlus model into a Qualcomm Hexagon HTP NPU
(Snapdragon 7+ Gen 2 / 8 Gen 2 / 8 Gen 3 / 8 Elite) + ARMv9 INT8 streaming package
AND bundles a phone-ready `<model_name>_npu.zip` for zero-ADB in-app import!

Usage:
    runtime\\python.exe sovits_tts_tools\\export_onnx_npu.py ^
        --name my_char ^
        --gpt GPT_weights_v2Pro/my_char-e8.ckpt ^
        --sovits SoVITS_weights_v2Pro/my_char_e8_s200.pth ^
        --ref-audio path/to/ref.wav ^
        --ref-text "参考音频对应文本。" ^
        --blend-base 0.25 ^
        --zip
"""
import os
import sys
import re
import json
import time
import math
import shutil
import argparse
from typing import Callable, Dict, Optional

# Allow running both as module and standalone script
_THIS_DIR = os.path.dirname(os.path.abspath(__file__))
if os.path.dirname(_THIS_DIR) not in sys.path:
    sys.path.insert(0, os.path.dirname(_THIS_DIR))

from sovits_tts_tools.common import (
    SPLITS,
    adb_push_npu_dir,
    build_fullband_pure_sovits,
    detect_sovits_version_from_dict,
    ensure_gpt_sovits_syspath,
    find_gpt_sovits_root,
    package_npu_zip,
    resolve_path,
    sanitize_model_name,
    verify_real_pyopenjtalk,
)

# Streaming window constants (must match Android OrtnpuEngine.java)
HOP_LENGTH = 640          # 20ms per z-frame @ 32kHz
SAMPLE_RATE = 32000
WINDOW_FRAMES = 48        # Static NPU window: 48 z-frames = 0.96s (30,720 samples < INT16_MAX 32767)
PAD_LEFT = 8              # 160ms left receptive-field context
PAD_RIGHT = 8             # 160ms right receptive-field lookahead
CORE_MAX = WINDOW_FRAMES - PAD_LEFT - PAD_RIGHT  # 32 interior frames (640ms)
XFADE_FRAMES = 2          # 40ms (1,280 samples) raised-cosine crossfade
FIRST_CORE_FRAMES = 14    # 280ms first audio packet for ultra-low TTFA


def _ensure_onnx_quant_compat():
    import onnx

    for _attr, _val in [
        ("FLOAT8E4M3FN", 17),
        ("FLOAT8E4M3FNUZ", 18),
        ("FLOAT8E5M2", 19),
        ("FLOAT8E5M2FNUZ", 20),
        ("UINT4", 21),
        ("INT4", 22),
    ]:
        if not hasattr(onnx.TensorProto, _attr):
            setattr(onnx.TensorProto, _attr, _val)


def auto_compact_prompt_slice(wav16k, raw_text: str):
    """
    Automatic compact prompt slicer:
    If reference audio > 3.6s and text has 2+ clauses, locates the deepest internal pause valley
    matching the first clause so T2S prefill stays fast while SoVITS ge/ge_512 keeps full studio timbre.
    """
    import librosa
    import numpy as np

    dur = len(wav16k) / 16000.0
    txt = raw_text.strip()
    if dur <= 3.6:
        return wav16k, txt
    parts = [p.strip() for p in re.split(r"([。！？.!?、，,])", txt) if p.strip()]
    clauses = []
    cur = ""
    for tok in parts:
        cur += tok
        if tok in "。！？.!?、，," and len(cur) >= 5:
            clauses.append(cur)
            cur = ""
    if cur:
        clauses.append(cur)
    if len(clauses) < 2:
        return wav16k, txt

    first_clause = clauses[0]
    ratio = len(first_clause) / max(1.0, float(len(txt)))
    est_sec = max(1.4, min(dur - 0.8, dur * ratio))
    lo_s = max(1.2, est_sec - 0.75)
    hi_s = min(min(3.6, dur - 0.5), est_sec + 0.85)
    if hi_s <= lo_s + 0.2:
        return wav16k, txt

    rms = librosa.feature.rms(y=wav16k, frame_length=480, hop_length=160, center=True)[0]
    i0, i1 = int(lo_s * 100), min(len(rms), int(hi_s * 100))
    if i1 <= i0 + 5:
        return wav16k, txt
    valley_idx = i0 + int(np.argmin(rms[i0:i1]))
    if float(rms[valley_idx]) < float(np.percentile(rms, 80)) * 0.22:
        cut_sec = valley_idx * 0.01
        print(f"  [AutoCompactPrompt] Sliced {dur:.2f}s -> {cut_sec:.2f}s at pause valley: {first_clause}", flush=True)
        return wav16k[: int(cut_sec * 16000)], first_clause
    return wav16k, txt


def _build_onnx_modules():
    import torch
    import torch.nn as nn
    import torch.nn.functional as F

    class UnifiedT2SBlockOnnx(nn.Module):
        def __init__(self, layer: nn.Module, num_heads: int, hidden_dim: int):
            super().__init__()
            self.num_heads = num_heads
            self.hidden_dim = hidden_dim
            self.head_dim = hidden_dim // num_heads
            self.scale = float(self.head_dim) ** -0.5

            self.qkv_w = nn.Parameter(layer.self_attn.in_proj_weight.detach().float().t().contiguous(), requires_grad=False)
            self.qkv_b = nn.Parameter(layer.self_attn.in_proj_bias.detach().float().contiguous(), requires_grad=False)
            self.out_w = nn.Parameter(layer.self_attn.out_proj.weight.detach().float().t().contiguous(), requires_grad=False)
            self.out_b = nn.Parameter(layer.self_attn.out_proj.bias.detach().float().contiguous(), requires_grad=False)
            self.l1_w = nn.Parameter(layer.linear1.weight.detach().float().t().contiguous(), requires_grad=False)
            self.l1_b = nn.Parameter(layer.linear1.bias.detach().float().contiguous(), requires_grad=False)
            self.l2_w = nn.Parameter(layer.linear2.weight.detach().float().t().contiguous(), requires_grad=False)
            self.l2_b = nn.Parameter(layer.linear2.bias.detach().float().contiguous(), requires_grad=False)
            self.norm1_w = nn.Parameter(layer.norm1.weight.detach().float().contiguous(), requires_grad=False)
            self.norm1_b = nn.Parameter(layer.norm1.bias.detach().float().contiguous(), requires_grad=False)
            self.norm1_eps = float(layer.norm1.eps)
            self.norm2_w = nn.Parameter(layer.norm2.weight.detach().float().contiguous(), requires_grad=False)
            self.norm2_b = nn.Parameter(layer.norm2.bias.detach().float().contiguous(), requires_grad=False)
            self.norm2_eps = float(layer.norm2.eps)

        def forward(self, x_2d: torch.Tensor, past_layer_kv: torch.Tensor, attn_bias: torch.Tensor):
            q_len = x_2d.shape[0]
            qkv = torch.matmul(x_2d, self.qkv_w) + self.qkv_b
            q, k, v = qkv.chunk(3, dim=-1)

            q_3d = q.view(q_len, self.num_heads, self.head_dim).permute(1, 0, 2)
            k_cur = k.view(q_len, self.num_heads, self.head_dim)
            v_cur = v.view(q_len, self.num_heads, self.head_dim)

            pk = past_layer_kv[:, 0, :, :]
            pv = past_layer_kv[:, 1, :, :]
            k_all = torch.cat([pk, k_cur], dim=0)
            v_all = torch.cat([pv, v_cur], dim=0)

            scores = torch.matmul(q_3d, k_all.permute(1, 2, 0)) * self.scale + attn_bias
            probs = F.softmax(scores, dim=-1)
            attn = torch.matmul(probs, v_all.permute(1, 0, 2)).permute(1, 0, 2).reshape(q_len, self.hidden_dim)

            x_2d = x_2d + (torch.matmul(attn, self.out_w) + self.out_b)
            x_2d = F.layer_norm(x_2d, [self.hidden_dim], self.norm1_w, self.norm1_b, self.norm1_eps)
            ff = F.relu(torch.matmul(x_2d, self.l1_w) + self.l1_b)
            x_2d = x_2d + (torch.matmul(ff, self.l2_w) + self.l2_b)
            x_2d = F.layer_norm(x_2d, [self.hidden_dim], self.norm2_w, self.norm2_b, self.norm2_eps)

            new_layer_kv = torch.stack([k_cur, v_cur], dim=1)
            return x_2d, new_layer_kv

    class UnifiedT2SOnnx(nn.Module):
        def __init__(self, raw_t2s: nn.Module):
            super().__init__()
            raw_t2s = raw_t2s.float().eval()
            self.model_dim = int(raw_t2s.model.model_dim)
            self.num_head = int(raw_t2s.model.num_head)
            self.num_layers = int(raw_t2s.model.num_layers)
            self.blocks = nn.ModuleList([
                UnifiedT2SBlockOnnx(raw_t2s.model.h.layers[i], self.num_head, self.model_dim)
                for i in range(self.num_layers)
            ])
            self.head_w = nn.Parameter(
                raw_t2s.model.ar_predict_layer.weight.detach().float().t().contiguous(),
                requires_grad=False,
            )

        def forward(self, x: torch.Tensor, past_kv: torch.Tensor, attn_bias: torch.Tensor):
            h = x
            new_kvs = []
            for i, blk in enumerate(self.blocks):
                h, l_kv = blk(h, past_kv[:, i, :, :, :], attn_bias)
                new_kvs.append(l_kv)
            new_kv = torch.stack(new_kvs, dim=1)
            logits = torch.matmul(h[-1:], self.head_w)
            return logits, new_kv

    class VitsEncFlowOnnx(nn.Module):
        def __init__(self, vq_model: nn.Module, ge: torch.Tensor, ge_512: torch.Tensor, noise_scale: float = 0.28):
            super().__init__()
            self.quantizer = vq_model.quantizer
            self.ssl_proj = vq_model.enc_p.ssl_proj
            self.encoder_ssl = vq_model.enc_p.encoder_ssl
            self.text_embedding = vq_model.enc_p.text_embedding
            self.encoder_text = vq_model.enc_p.encoder_text
            self.mrte = vq_model.enc_p.mrte
            self.encoder2 = vq_model.enc_p.encoder2
            self.proj = vq_model.enc_p.proj
            self.flow = vq_model.flow
            self.out_channels = int(vq_model.enc_p.out_channels)
            self.ssl_dim = int(vq_model.ssl_dim)
            self.is_25hz = (vq_model.semantic_frame_rate == "25hz")
            self.eps_gain = float(noise_scale / 0.5)
            self.register_buffer("ge", ge.clone().detach().float().contiguous())
            self.register_buffer("ge_512", ge_512.clone().detach().float().contiguous())

        def forward(self, text_seq: torch.Tensor, pred_semantic: torch.Tensor, eps: torch.Tensor):
            quantized = self.quantizer.decode(pred_semantic)
            if self.is_25hz:
                dquantized = torch.cat([quantized, quantized], dim=0).permute(1, 2, 0)
                quantized = dquantized.contiguous().view(1, self.ssl_dim, -1)

            y_mask = torch.ones_like(quantized[:, :1, :])
            x = self.ssl_proj(quantized)
            y = self.encoder_ssl(x, y_mask)

            text_emb = self.text_embedding(text_seq).transpose(1, 2)
            text_mask = torch.ones_like(text_emb[:, :1, :])
            text_emb = self.encoder_text(text_emb, text_mask)
            y = self.mrte(y, y_mask, text_emb, text_mask, self.ge_512)
            y = self.encoder2(y, y_mask)

            in_ones = torch.ones_like(y[0, 0, :])
            out_ones = torch.ones_like(eps[0, 0, :])
            in_f = in_ones.sum()
            out_f = out_ones.sum()
            out_grid = out_ones.cumsum(0) - 0.5
            src = torch.clamp(out_grid * (in_f / out_f) - 0.5, min=0.0)
            max_idx = torch.clamp(in_f - 1.0, min=0.0)
            src = torch.minimum(src, max_idx)
            idx0 = src.floor().long()
            idx1 = torch.minimum(idx0 + 1, max_idx.long())
            w = (src - idx0.to(y.dtype)).view(1, 1, -1)
            y0 = torch.index_select(y, 2, idx0)
            y1 = torch.index_select(y, 2, idx1)
            y_interp = y0 + (y1 - y0) * w

            out_mask = torch.ones_like(eps[:, :1, :])
            stats = self.proj(y_interp) * out_mask
            m_p, logs_p = torch.split(stats, self.out_channels, dim=1)
            z_p = m_p + (eps * self.eps_gain) * torch.exp(logs_p)
            z = self.flow(z_p, out_mask, g=self.ge, reverse=True)
            return z

    def conv1d_to_conv2d(c1: nn.Conv1d) -> nn.Conv2d:
        c2 = nn.Conv2d(
            c1.in_channels, c1.out_channels,
            kernel_size=(1, c1.kernel_size[0]), stride=(1, c1.stride[0]),
            padding=(0, c1.padding[0]), dilation=(1, c1.dilation[0]),
            groups=c1.groups, bias=(c1.bias is not None),
        )
        c2.weight = nn.Parameter(c1.weight.detach().float().unsqueeze(2).contiguous(), requires_grad=False)
        if c1.bias is not None:
            c2.bias = nn.Parameter(c1.bias.detach().float().contiguous(), requires_grad=False)
        return c2

    def convT1d_to_convT2d(ct1: nn.ConvTranspose1d) -> nn.ConvTranspose2d:
        ct2 = nn.ConvTranspose2d(
            ct1.in_channels, ct1.out_channels,
            kernel_size=(1, ct1.kernel_size[0]), stride=(1, ct1.stride[0]),
            padding=(0, ct1.padding[0]), output_padding=(0, ct1.output_padding[0]),
            groups=ct1.groups, dilation=(1, ct1.dilation[0]),
            bias=(ct1.bias is not None),
        )
        ct2.weight = nn.Parameter(ct1.weight.detach().float().unsqueeze(2).contiguous(), requires_grad=False)
        if ct1.bias is not None:
            ct2.bias = nn.Parameter(ct1.bias.detach().float().contiguous(), requires_grad=False)
        return ct2

    class ResBlock1_2D(nn.Module):
        def __init__(self, rb1: nn.Module, lrelu_slope: float = 0.1):
            super().__init__()
            self.lrelu_slope = lrelu_slope
            self.has_convs2 = hasattr(rb1, "convs2")
            if self.has_convs2:
                self.convs1 = nn.ModuleList([conv1d_to_conv2d(c) for c in rb1.convs1])
                self.convs2 = nn.ModuleList([conv1d_to_conv2d(c) for c in rb1.convs2])
            else:
                self.convs1 = nn.ModuleList([conv1d_to_conv2d(c) for c in rb1.convs])
                self.convs2 = nn.ModuleList()

        def forward(self, x: torch.Tensor) -> torch.Tensor:
            if self.has_convs2:
                for c1, c2 in zip(self.convs1, self.convs2):
                    xt = F.leaky_relu(x, self.lrelu_slope)
                    xt = c1(xt)
                    xt = F.leaky_relu(xt, self.lrelu_slope)
                    xt = c2(xt)
                    x = xt + x
            else:
                for c in self.convs1:
                    xt = F.leaky_relu(x, self.lrelu_slope)
                    xt = c(xt)
                    x = xt + x
            return x

    class HiFiGAN4DOnnx(nn.Module):
        def __init__(self, dec: nn.Module, ge: torch.Tensor):
            super().__init__()
            if hasattr(dec, "cond") and dec.cond is not None:
                with torch.no_grad():
                    cond_bias = dec.cond(ge)[0, :, 0].detach().float()
                    if dec.conv_pre.bias is None:
                        dec.conv_pre.bias = nn.Parameter(cond_bias.contiguous(), requires_grad=False)
                    else:
                        dec.conv_pre.bias.data = (dec.conv_pre.bias.data.float() + cond_bias).contiguous()

            self.num_kernels = int(dec.num_kernels)
            self.num_upsamples = int(dec.num_upsamples)
            self.inv_kernels = float(1.0 / self.num_kernels)
            self.conv_pre = conv1d_to_conv2d(dec.conv_pre)
            self.ups = nn.ModuleList([convT1d_to_convT2d(u) for u in dec.ups])
            self.resblocks = nn.ModuleList([ResBlock1_2D(rb, 0.1) for rb in dec.resblocks])
            self.conv_post = conv1d_to_conv2d(dec.conv_post)

        def forward(self, z_4d: torch.Tensor) -> torch.Tensor:
            x = self.conv_pre(z_4d)
            for i in range(self.num_upsamples):
                x = F.leaky_relu(x, 0.1)
                x = self.ups[i](x)
                xs = self.resblocks[i * self.num_kernels](x)
                for j in range(1, self.num_kernels):
                    xs = xs + self.resblocks[i * self.num_kernels + j](x)
                x = xs * self.inv_kernels
            x = F.leaky_relu(x, 0.01)
            x = self.conv_post(x)
            x = torch.tanh(x)
            return x

    return UnifiedT2SOnnx, VitsEncFlowOnnx, HiFiGAN4DOnnx


def _sample_token_np(logits_1d, prev_tokens, top_k=15, top_p=0.6, temperature=0.55, rep_penalty=1.35, rng=None):
    import numpy as np

    logits = logits_1d.astype(np.float64, copy=True)
    if rep_penalty != 1.0 and len(prev_tokens) > 0:
        uniq = np.unique(prev_tokens)
        sc = logits[uniq]
        logits[uniq] = np.where(sc < 0, sc * rep_penalty, sc / rep_penalty)
    k = min(top_k, logits.shape[0]) if top_k > 0 else logits.shape[0]
    top_idx = np.argpartition(logits, -k)[-k:]
    top_v = logits[top_idx]
    order = np.argsort(-top_v)
    top_idx = top_idx[order]
    top_v = top_v[order] / max(temperature, 1e-5)
    top_v -= np.max(top_v)
    probs = np.exp(top_v)
    probs /= np.sum(probs)
    if top_p < 1.0:
        cum = np.cumsum(probs)
        mask = cum > top_p
        mask[0] = False
        probs[mask] = 0.0
        probs /= np.sum(probs)
    choice = (rng or np.random).choice(len(top_idx), p=probs)
    return int(top_idx[choice]), int(np.argmax(logits_1d))


def stream_synthesize_ort(
    sess_t2s, sess_enc, sess_dec, tables, t_ids_raw,
    top_k=15, top_p=0.6, temperature=0.55, speed=1.0, seed=42,
):
    import numpy as np

    rng = np.random.default_rng(seed)
    t0 = time.perf_counter()

    t_ids = np.array(t_ids_raw, dtype=np.int64)
    if len(t_ids) > 2:
        mid = t_ids[:-1]
        mid = np.where((mid == 3) | (mid == 0) | (mid == 4), 1, mid)
        t_ids = np.concatenate([mid, t_ids[-1:]])

    use_zh = bool(np.any(tables["is_zh_sym"][t_ids] > 0)) and tables["has_dual_prompt"]
    ref_x = tables["ref_x_zh"] if use_zh else tables["ref_x_ja"]
    prompt_pos = tables["prompt_pos_zh"] if use_zh else tables["prompt_pos_ja"]
    prompts = tables["prompts_zh"] if use_zh else tables["prompts_ja"]

    t_x = tables["text_emb_fused"][t_ids]
    x_2d = np.concatenate([ref_x, t_x], axis=0)
    x_len = x_2d.shape[0]
    x_2d = x_2d * tables["text_x_scale"] + tables["text_alpha"] * tables["text_pe"][:x_len]

    y_len = prompt_pos.shape[0]
    src_len = x_len + y_len
    xy_2d = np.concatenate([x_2d, prompt_pos], axis=0).astype(np.float32)

    attn_bias = np.zeros((1, src_len, src_len), dtype=np.float32)
    attn_bias[:, :x_len, x_len:] = -10000.0
    tri = np.triu(np.ones((y_len, y_len), dtype=np.float32), k=1) * (-10000.0)
    attn_bias[:, x_len:, x_len:] = tri

    empty_kv = np.empty((0, 24, 2, 16, 32), dtype=np.float32)
    logits, init_kv = sess_t2s.run(None, {"x": xy_2d, "past_kv": empty_kv, "attn_bias": attn_bias})

    max_steps = min(1500, max(120, len(t_ids) * 25))
    kv_buf = np.empty((src_len + max_steps + 2, 24, 2, 16, 32), dtype=np.float32)
    kv_buf[:src_len] = init_kv
    cur_pos = src_len

    all_tokens = list(prompts.tolist())
    gen_tokens = []
    tok0, _ = _sample_token_np(logits[0, :-1], np.array(all_tokens), top_k, top_p, temperature, 1.35, rng)
    all_tokens.append(tok0)
    gen_tokens.append(tok0)

    utterance_eps = (rng.standard_normal((1, 192, 3200)).astype(np.float32)) * 0.5
    zero_bias = np.zeros((1, 1, 1), dtype=np.float32)
    text_seq_2d = t_ids.reshape(1, -1)

    xfade_len = XFADE_FRAMES * HOP_LENGTH
    k_idx = np.arange(xfade_len, dtype=np.float32)
    xfade_w = 0.5 * (1.0 - np.cos(np.pi * (k_idx + 0.5) / xfade_len))
    xfade_tail = None
    cursor = 0
    pcm_chunks = []
    ttfa_ms = None

    def flush_available_chunks(is_final):
        nonlocal cursor, xfade_tail, ttfa_ms
        if len(gen_tokens) == 0:
            return
        sem_arr = np.array(gen_tokens, dtype=np.int64).reshape(1, 1, -1)
        target_z_len = (len(gen_tokens) * 2) if abs(speed - 1.0) < 1e-3 else (int(float(len(gen_tokens) * 2) / speed) + 1)
        z = sess_enc.run(None, {
            "text_seq": text_seq_2d,
            "pred_semantic": sem_arr,
            "eps": utterance_eps[:, :, :target_z_len],
        })[0]
        Z_cur = z.shape[2]

        while True:
            if not is_final:
                need = FIRST_CORE_FRAMES if cursor == 0 else (CORE_MAX - 2)
                avail = Z_cur - PAD_RIGHT - cursor
                if avail < need:
                    break
                L = min(CORE_MAX, avail)
                r_ctx = min(PAD_RIGHT, Z_cur - (cursor + L))
            else:
                rem = Z_cur - cursor
                if rem <= 0:
                    break
                L = min(CORE_MAX, rem)
                r_ctx = min(PAD_RIGHT, Z_cur - (cursor + L))

            l_ctx = min(PAD_LEFT, cursor)
            z_win = np.zeros((1, 192, 1, WINDOW_FRAMES), dtype=np.float32)
            dst_start = PAD_LEFT - l_ctx
            src_start = cursor - l_ctx
            copy_len = l_ctx + L + r_ctx
            z_win[:, :, 0, dst_start : dst_start + copy_len] = z[:, :, src_start : src_start + copy_len]

            wav_win = sess_dec.run(None, {"z_chunk": z_win})[0].reshape(-1)
            seg = wav_win[PAD_LEFT * HOP_LENGTH : (PAD_LEFT + L) * HOP_LENGTH].copy()

            is_last_piece = is_final and (cursor + L >= Z_cur)
            if xfade_tail is not None:
                ov = min(xfade_len, len(seg))
                seg[:ov] = xfade_tail[:ov] * (1.0 - xfade_w[:ov]) + seg[:ov] * xfade_w[:ov]

            if is_last_piece:
                emit = seg
                xfade_tail = None
                cursor += L
            else:
                emit = seg[:-xfade_len]
                xfade_tail = seg[-xfade_len:].copy()
                cursor += (L - XFADE_FRAMES)

            if len(emit) > 0:
                if ttfa_ms is None:
                    ttfa_ms = (time.perf_counter() - t0) * 1000.0
                pcm_chunks.append(emit)

            if is_last_piece:
                break

    eos_id = tables["eos_id"]
    min_eos_steps = max(11, int(len(t_ids) * 1.62)) if use_zh else max(10, int(len(t_ids) * 0.65))
    for idx in range(1, max_steps):
        last_tok = gen_tokens[-1]
        pe_idx = min(y_len + idx - 1, tables["audio_pe"].shape[0] - 1)
        step_in = (tables["audio_emb_w"][last_tok : last_tok + 1] * tables["audio_x_scale"]
                   + tables["audio_alpha"] * tables["audio_pe"][pe_idx : pe_idx + 1]).astype(np.float32)
        logits_s, new_kv = sess_t2s.run(None, {
            "x": step_in,
            "past_kv": kv_buf[:cur_pos],
            "attn_bias": zero_bias,
        })
        kv_buf[cur_pos : cur_pos + 1] = new_kv
        cur_pos += 1

        mask_eos = (idx < min_eos_steps)
        row = logits_s[0, :-1] if mask_eos else logits_s[0]
        tok, argmax_tok = _sample_token_np(row, np.array(all_tokens), top_k, top_p, temperature, 1.35, rng)
        if (not mask_eos) and (argmax_tok == eos_id or tok == eos_id):
            break
        all_tokens.append(tok)
        gen_tokens.append(tok)
        if len(gen_tokens) > tables["early_stop_num"]:
            break

        est_z = (len(gen_tokens) * 2) if abs(speed - 1.0) < 1e-3 else (int(float(len(gen_tokens) * 2) / speed) + 1)
        need_core = FIRST_CORE_FRAMES if cursor == 0 else (CORE_MAX - 2)
        if est_z - PAD_RIGHT - cursor >= need_core:
            flush_available_chunks(is_final=False)

    flush_available_chunks(is_final=True)
    if xfade_tail is not None and len(xfade_tail) > 0:
        pcm_chunks.append(xfade_tail)

    full_wav = np.concatenate(pcm_chunks) if pcm_chunks else np.zeros(1600, dtype=np.float32)
    total_ms = (time.perf_counter() - t0) * 1000.0
    if ttfa_ms is None:
        ttfa_ms = total_ms
    return full_wav, ttfa_ms, total_ms, len(pcm_chunks)


def export_model_to_npu(
    model_name: str,
    gpt_ckpt: str,
    sovits_pth: str,
    ref_audio: str,
    ref_text: str,
    ref_lang: str = "ja",
    ref_audio_zh: Optional[str] = None,
    ref_text_zh: Optional[str] = None,
    version: str = "auto",
    temperature: float = 0.55,
    noise_scale: float = 0.28,
    blend_base: float = 0.0,
    make_zip: bool = True,
    push_adb: bool = False,
    gpt_sovits_dir: Optional[str] = None,
    out_root: Optional[str] = None,
    progress_cb: Optional[Callable[[float, str], None]] = None,
) -> Dict:
    """
    Universal programmatic API for exporting ANY GPT-SoVITS v2Pro/v2ProPlus model
    to Android QNN HTP NPU streaming format (`v3_onnx_npu`) + `<model_name>_npu.zip`.
    """
    def report(frac: float, msg: str):
        print(msg, flush=True)
        if progress_cb:
            progress_cb(frac, msg)

    gpt_root = find_gpt_sovits_root(gpt_sovits_dir)
    ensure_gpt_sovits_syspath(gpt_root)
    prev_cwd = os.getcwd()
    os.chdir(gpt_root)

    try:
        verify_real_pyopenjtalk(gpt_root)
        _ensure_onnx_quant_compat()

        import numpy as np
        import torch
        import torch.nn as nn
        import torch.nn.functional as F
        import torchaudio
        import librosa
        import soundfile
        import onnx
        import onnxruntime as ort
        from onnxruntime.quantization import quantize, quantize_dynamic, QuantType, CalibrationDataReader
        from onnxruntime.quantization.execution_providers.qnn import get_qnn_qdq_config, qnn_preprocess_model

        from GPT_SoVITS import text as text_mod
        from GPT_SoVITS.feature_extractor import cnhubert
        from GPT_SoVITS.module.models_onnx import SynthesizerTrn
        from GPT_SoVITS.module.mel_processing import spectrogram_torch
        from GPT_SoVITS.sv import SV
        from GPT_SoVITS.text import cleaned_text_to_sequence
        from GPT_SoVITS.text.cleaner import clean_text
        from GPT_SoVITS.text.LangSegmenter import LangSegmenter
        from GPT_SoVITS.AR.models.t2s_lightning_module import Text2SemanticLightningModule
        from GPT_SoVITS.process_ckpt import load_sovits_new

        class DictToAttrRecursive(dict):
            def __init__(self, input_dict):
                super().__init__(input_dict)
                for key, value in input_dict.items():
                    if isinstance(value, dict):
                        value = DictToAttrRecursive(value)
                    self[key] = value
                    setattr(self, key, value)

        def get_raw_t2s_model(dict_s1_in):
            c = dict_s1_in["config"]
            c["model"]["dropout"] = float(c["model"]["dropout"])
            m = Text2SemanticLightningModule(c, "****", is_train=False)
            m.load_state_dict(dict_s1_in["weight"])
            return m.eval()

        UnifiedT2SOnnx, VitsEncFlowOnnx, HiFiGAN4DOnnx = _build_onnx_modules()

        clean_name = sanitize_model_name(model_name)
        gpt_abs = resolve_path(gpt_root, gpt_ckpt)
        sovits_abs = resolve_path(gpt_root, sovits_pth)
        ref_abs = resolve_path(gpt_root, ref_audio)
        if not os.path.isfile(gpt_abs):
            raise FileNotFoundError(f"找不到 GPT 权重: {gpt_abs}")
        if not os.path.isfile(sovits_abs):
            raise FileNotFoundError(f"找不到 SoVITS 权重: {sovits_abs}")
        if not os.path.isfile(ref_abs):
            raise FileNotFoundError(f"找不到参考音频: {ref_abs}")

        models_out_base = out_root or os.path.join(gpt_root, "android_models")
        out_dir = os.path.join(models_out_base, clean_name, "onnx_npu")
        os.makedirs(out_dir, exist_ok=True)

        # Optional lightweight pure-studio fullband anti-hoarseness fusion (zero training!)
        tmp_blended_pth = None
        if blend_base and float(blend_base) > 0.0:
            report(0.05, f"[0/5] 正在执行全频段防沙哑底模融合 (blend={blend_base:.2f})...")
            tmp_blended_pth = os.path.join(out_dir, "_tmp_fullband_sovits.pth")
            sovits_abs, detected_ver = build_fullband_pure_sovits(
                gpt_root, sovits_abs, tmp_blended_pth, base_blend=float(blend_base), restore_zh_emb=True
            )
            ver = detected_ver if version == "auto" else version
        else:
            probe = load_sovits_new(sovits_abs)
            ver = detect_sovits_version_from_dict(probe, version)
            del probe

        report(0.10, f"[1/5] 加载 {clean_name} ({ver}, noise_scale={noise_scale}) 并提取参考特征...")
        cnhubert.cnhubert_base_path = os.path.join(
            gpt_root, "GPT_SoVITS", "pretrained_models", "chinese-hubert-base"
        ).replace("\\", "/")

        def get_phones_zero_bert(text_in, language, final=False):
            text_in = re.sub(r" {2,}", " ", text_in.strip())
            textlist, langlist = [], []
            if language in ("ja", "all_ja"):
                for tmp in LangSegmenter.getTexts(text_in, "ja"):
                    langlist.append(tmp["lang"])
                    textlist.append(tmp["text"])
            elif language in ("zh", "all_zh"):
                for tmp in LangSegmenter.getTexts(text_in, "zh"):
                    langlist.append(tmp["lang"])
                    textlist.append(tmp["text"])
            else:
                for tmp in LangSegmenter.getTexts(text_in):
                    langlist.append(tmp["lang"])
                    textlist.append(tmp["text"])
            phones_all = []
            for seg_t, seg_l in zip(textlist, langlist):
                seg_l = seg_l.replace("all_", "")
                phs, _, _ = clean_text(seg_t, seg_l, "v2")
                phones_all.append(cleaned_text_to_sequence(phs, "v2"))
            phones = sum(phones_all, [])
            if not final and len(phones) < 6:
                return get_phones_zero_bert("." + text_in, language, final=True)
            return phones, torch.zeros((1024, len(phones)), dtype=torch.float32)

        # Patch MultiHeadAttention in attentions_onnx for zero-Pad/zero-Slice dynamic ONNX export
        import module.attentions_onnx as _att_mod1
        from GPT_SoVITS.module import attentions_onnx as _att_mod2

        def _dynamic_attention(self, query, key, value, mask=None):
            h = int(self.n_heads)
            dk = int(self.k_channels)
            ch = int(self.channels)
            inv_sqrt_dk = float(1.0 / math.sqrt(dk))

            q = query.view(1, h, dk, -1).transpose(2, 3)
            k = key.view(1, h, dk, -1).transpose(2, 3)
            v = value.view(1, h, dk, -1).transpose(2, 3)
            q_scaled = q * inv_sqrt_dk
            scores = torch.matmul(q_scaled, k.transpose(-2, -1))

            rel_mask_f = None
            if self.window_size is not None:
                w = int(self.window_size)
                win_len = 2 * w + 1
                pos = torch.ones_like(q[0, 0, :, 0]).cumsum(0) - 1.0
                rel_diff = (pos.unsqueeze(0) - pos.unsqueeze(1) + float(w)).round().long()
                bins = torch.arange(win_len, device=q.device, dtype=torch.long).view(1, 1, win_len)
                rel_mask_f = (rel_diff.unsqueeze(-1) == bins).to(q.dtype)

                all_rel_k = torch.matmul(q_scaled, self.emb_rel_k.unsqueeze(0).transpose(-2, -1))
                scores_local = torch.bmm(
                    all_rel_k[0].transpose(0, 1),
                    rel_mask_f.transpose(1, 2),
                ).transpose(0, 1).unsqueeze(0)
                scores = scores + scores_local

            if mask is not None:
                scores = scores.masked_fill(mask == 0, -1e4)

            p_attn = F.softmax(scores, dim=-1)
            output = torch.matmul(p_attn, v)

            if self.window_size is not None and rel_mask_f is not None:
                p_rel = torch.bmm(p_attn[0].transpose(0, 1), rel_mask_f).transpose(0, 1).unsqueeze(0)
                output = output + torch.matmul(p_rel, self.emb_rel_v.unsqueeze(0))

            output = output.transpose(2, 3).contiguous().view(1, ch, -1)
            return output, p_attn

        _att_mod1.MultiHeadAttention.attention = _dynamic_attention
        _att_mod2.MultiHeadAttention.attention = _dynamic_attention

        zero_wav = np.zeros(int(16000 * 0.20), dtype=np.float32)
        ssl_model = cnhubert.get_model().model.cpu().float().eval()

        dict_s2 = load_sovits_new(sovits_abs)
        hps = DictToAttrRecursive(dict_s2["config"])
        hps.model["version"] = ver
        hps.model.version = ver
        hps.model["semantic_frame_rate"] = "25hz"
        hps.model.semantic_frame_rate = "25hz"
        vq_model = SynthesizerTrn(
            hps.data.filter_length // 2 + 1,
            hps.train.segment_size // hps.data.hop_length,
            n_speakers=hps.data.n_speakers,
            **hps.model,
        )
        w_fp32 = {k: v.float() if torch.is_tensor(v) and v.is_floating_point() else v for k, v in dict_s2["weight"].items()}
        vq_model.load_state_dict(w_fp32, strict=False)
        vq_model.dec.remove_weight_norm()
        for sub_m in vq_model.modules():
            try:
                nn.utils.remove_weight_norm(sub_m)
            except ValueError:
                pass
        vq_model = vq_model.cpu().float().eval()
        for p in vq_model.parameters():
            p.requires_grad_(False)

        sr1 = int(hps.data.sampling_rate)
        audio, sr0 = torchaudio.load(ref_abs)
        audio = audio.float()
        if audio.shape[0] > 1:
            audio = audio.mean(0, keepdim=True)
        if sr0 != sr1:
            audio = torchaudio.transforms.Resample(sr0, sr1)(audio)
        maxx = audio.abs().max()
        if maxx > 1:
            audio = audio / min(2.0, float(maxx))
        refer = spectrogram_torch(
            audio, hps.data.filter_length, hps.data.sampling_rate,
            hps.data.hop_length, hps.data.win_length, center=False,
        ).float()
        audio_16k_sv = torchaudio.transforms.Resample(sr1, 16000)(audio).float()

        wav16k_primary_raw, _ = librosa.load(ref_abs, sr=16000, mono=True)
        wav16k_primary, prompt_text_primary = auto_compact_prompt_slice(wav16k_primary_raw, ref_text.strip())
        if prompt_text_primary[-1] not in SPLITS:
            prompt_text_primary += "。"

        wav16k_primary_pad = torch.from_numpy(np.concatenate([wav16k_primary, zero_wav])).float().unsqueeze(0)
        sv = SV("cpu", False)
        with torch.no_grad():
            ssl_p = ssl_model(wav16k_primary_pad)["last_hidden_state"].transpose(1, 2)
            prompts_ja = vq_model.extract_latent(ssl_p)[0, 0].unsqueeze(0)
            sv_emb_raw = sv.compute_embedding3(audio_16k_sv)
            refer_mask = torch.ones_like(refer[:1, :1, :])
            ge = vq_model.ref_enc(refer[:, :704] * refer_mask, refer_mask)
            if vq_model.is_v2pro:
                ge = ge + vq_model.sv_emb(sv_emb_raw).unsqueeze(-1)
                ge = vq_model.prelu(ge)
                ge_512 = vq_model.ge_to512(ge.transpose(2, 1)).transpose(2, 1)
            else:
                ge_512 = ge

        ref_ids_ja, ref_bert_ja_T = get_phones_zero_bert(prompt_text_primary, ref_lang)
        ref_seq_ja = torch.LongTensor([ref_ids_ja])
        ref_bert_ja = ref_bert_ja_T.T.unsqueeze(0).float()

        has_dual = bool(ref_audio_zh and ref_text_zh and os.path.isfile(resolve_path(gpt_root, ref_audio_zh)))
        if has_dual:
            zh_abs = resolve_path(gpt_root, ref_audio_zh)
            wav16k_zh_raw, _ = librosa.load(zh_abs, sr=16000, mono=True)
            wav16k_zh, zh_txt = auto_compact_prompt_slice(wav16k_zh_raw, ref_text_zh.strip())
            if zh_txt[-1] not in SPLITS:
                zh_txt += "。"
            wav16k_zh_pad = torch.from_numpy(np.concatenate([wav16k_zh, zero_wav])).float().unsqueeze(0)
            with torch.no_grad():
                ssl_zh = ssl_model(wav16k_zh_pad)["last_hidden_state"].transpose(1, 2)
                prompts_zh = vq_model.extract_latent(ssl_zh)[0, 0].unsqueeze(0)
            ref_ids_zh, ref_bert_zh_T = get_phones_zero_bert(zh_txt, "zh")
            ref_seq_zh = torch.LongTensor([ref_ids_zh])
            ref_bert_zh = ref_bert_zh_T.T.unsqueeze(0).float()
        else:
            prompts_zh, ref_seq_zh, ref_bert_zh = prompts_ja, ref_seq_ja, ref_bert_ja

        # [2/5] Export T2S INT8 ONNX
        report(0.28, "[2/5] 导出自回归 GPT 并执行 ARMv9 INT8 动态量化...")
        dict_s1 = torch.load(gpt_abs, map_location="cpu", weights_only=False)
        raw_t2s = get_raw_t2s_model(dict_s1).to("cpu").float().eval()
        for p in raw_t2s.parameters():
            p.requires_grad_(False)

        with torch.no_grad():
            ref_x_ja = (raw_t2s.model.ar_text_embedding(ref_seq_ja) + raw_t2s.model.bert_proj(ref_bert_ja))[0].cpu().numpy().astype(np.float32)
            prompt_pos_ja = raw_t2s.model.ar_audio_position(raw_t2s.model.ar_audio_embedding(prompts_ja))[0].cpu().numpy().astype(np.float32)
            ref_x_zh = (raw_t2s.model.ar_text_embedding(ref_seq_zh) + raw_t2s.model.bert_proj(ref_bert_zh))[0].cpu().numpy().astype(np.float32)
            prompt_pos_zh = raw_t2s.model.ar_audio_position(raw_t2s.model.ar_audio_embedding(prompts_zh))[0].cpu().numpy().astype(np.float32)

            text_emb_w = raw_t2s.model.ar_text_embedding.word_embeddings.weight.detach().float()
            bert_bias = raw_t2s.model.bert_proj.bias.detach().float().unsqueeze(0)
            text_emb_fused = (text_emb_w + bert_bias).cpu().numpy().astype(np.float32)
            text_pe = raw_t2s.model.ar_text_position.pe[0, :600, :].detach().float().cpu().numpy().astype(np.float32)
            audio_emb_w = raw_t2s.model.ar_audio_embedding.word_embeddings.weight.detach().float().cpu().numpy().astype(np.float32)
            audio_pe = raw_t2s.model.ar_audio_position.pe[0, :1800, :].detach().float().cpu().numpy().astype(np.float32)

        sym_map = text_mod._symbol_to_id_v2
        max_sym_id = max(732, max(sym_map.values()) + 1)
        is_zh_sym = np.zeros(max_sym_id, dtype=np.int32)
        for sym_str, sym_id in sym_map.items():
            if len(sym_str) >= 2 and sym_str[-1] in "12345" and sym_str[:-1].isalpha() and sym_str[0].islower():
                is_zh_sym[sym_id] = 1

        t2s_unified = UnifiedT2SOnnx(raw_t2s).eval()
        t2s_fp32_tmp = os.path.join(out_dir, "_t2s_fp32_tmp.onnx")
        t2s_int8_path = os.path.join(out_dir, "t2s_int8.onnx")

        torch.onnx.export(
            t2s_unified,
            (
                torch.randn(16, 512, dtype=torch.float32),
                torch.randn(24, 24, 2, 16, 32, dtype=torch.float32),
                torch.zeros(1, 16, 40, dtype=torch.float32),
            ),
            t2s_fp32_tmp,
            input_names=["x", "past_kv", "attn_bias"],
            output_names=["logits", "new_kv"],
            dynamic_axes={
                "x": {0: "q_len"},
                "past_kv": {0: "past_len"},
                "attn_bias": {1: "bias_q", 2: "bias_kv"},
                "new_kv": {0: "q_len"},
            },
            opset_version=17,
        )
        om_t2s = onnx.load(t2s_fp32_tmp)
        exclude_nodes = [n.name for n in om_t2s.graph.node if "logits" in n.output]
        quantize_dynamic(
            t2s_fp32_tmp, t2s_int8_path,
            weight_type=QuantType.QUInt8,
            op_types_to_quantize=["MatMul"],
            nodes_to_exclude=exclude_nodes,
        )
        os.remove(t2s_fp32_tmp)

        # [3/5] Export VitsEncFlow ONNX
        report(0.45, "[3/5] 导出动态语速相位一致 Flow (vits_enc_flow.onnx)...")
        enc_flow = VitsEncFlowOnnx(vq_model, ge, ge_512, noise_scale=noise_scale).eval()
        enc_flow_path = os.path.join(out_dir, "vits_enc_flow.onnx")
        torch.onnx.export(
            enc_flow,
            (
                torch.LongTensor([[222, 229, 322, 64, 227, 160, 125, 3]]),
                prompts_ja[:, : min(22, prompts_ja.shape[1])].unsqueeze(0).long(),
                torch.randn(1, 192, min(22, prompts_ja.shape[1]) * 2, dtype=torch.float32) * 0.5,
            ),
            enc_flow_path,
            input_names=["text_seq", "pred_semantic", "eps"],
            output_names=["z"],
            dynamic_axes={
                "text_seq": {1: "text_len"},
                "pred_semantic": {2: "sem_len"},
                "eps": {2: "target_len"},
                "z": {2: "target_len"},
            },
            opset_version=17,
        )

        # [4/5] Export & Calibrate Static 4D QNN HTP W8A16 HiFi-GAN Vocoder
        report(0.58, "[4/5] 导出并校准高通 Hexagon HTP NPU 声码器 (W8A16 Per-Channel QDQ)...")
        hifigan_4d = HiFiGAN4DOnnx(vq_model.dec, ge).eval()
        hifigan_fp32_tmp = os.path.join(out_dir, "_hifigan_fp32_tmp.onnx")
        hifigan_pre_tmp = os.path.join(out_dir, "_hifigan_pre_tmp.onnx")
        hifigan_path = os.path.join(out_dir, "hifigan_dec.onnx")

        torch.onnx.export(
            hifigan_4d,
            (torch.randn(1, 192, 1, WINDOW_FRAMES, dtype=torch.float32),),
            hifigan_fp32_tmp,
            input_names=["z_chunk"],
            output_names=["audio_chunk"],
            opset_version=17,
        )

        calib_windows = []
        calib_rng = np.random.default_rng(2026)
        calib_texts = [
            ("こんにちは、今日はいい天気ですね。一緒に遊びましょう！", "ja"),
            ("你好，今天天气真不错，我们一起去玩吧！", "zh"),
            ("早上好，这家甜品店的草莓蛋糕味道非常地道，欢迎品尝。", "zh"),
        ]
        with torch.no_grad():
            for c_txt, c_lang in calib_texts:
                c_ids, _ = get_phones_zero_bert(c_txt, c_lang)
                if len(c_ids) > 2:
                    c_ids = [1 if x in (0, 3, 4) else x for x in c_ids[:-1]] + [c_ids[-1]]
                c_t = torch.LongTensor([c_ids])
                use_c_zh = (c_lang == "zh" and has_dual)
                p_src = prompts_zh if use_c_zh else prompts_ja
                r_seq = ref_seq_zh if use_c_zh else ref_seq_ja
                all_c_ph = torch.cat([r_seq, c_t], dim=1)
                all_c_b = torch.zeros((1, 1024, all_c_ph.shape[1]), dtype=torch.float32)
                torch.manual_seed(42)
                pred_c, idx_c = raw_t2s.model.infer_panel(
                    all_c_ph, torch.tensor([all_c_ph.shape[1]]), p_src, all_c_b,
                    top_k=15, top_p=0.6, early_stop_num=500, temperature=0.55,
                )
                c_sem = pred_c[:, -idx_c:].unsqueeze(0).long()
                z_len = c_sem.shape[2] * 2
                c_eps = torch.from_numpy((calib_rng.standard_normal((1, 192, z_len)).astype(np.float32)) * 0.5)
                z_real = enc_flow(c_t, c_sem, c_eps).cpu().numpy()
                w0 = np.zeros((1, 192, 1, WINDOW_FRAMES), dtype=np.float32)
                take0 = min(WINDOW_FRAMES - PAD_LEFT, z_real.shape[2])
                w0[:, :, 0, PAD_LEFT : PAD_LEFT + take0] = z_real[:, :, :take0]
                calib_windows.append({"z_chunk": w0})
                for st in range(0, max(1, z_real.shape[2] - WINDOW_FRAMES + 1), 16):
                    seg_z = z_real[:, :, st : st + WINDOW_FRAMES]
                    w_mid = np.zeros((1, 192, 1, WINDOW_FRAMES), dtype=np.float32)
                    w_mid[:, :, 0, : seg_z.shape[2]] = seg_z
                    calib_windows.append({"z_chunk": w_mid})
                if z_real.shape[2] > PAD_LEFT:
                    w_tail = np.zeros((1, 192, 1, WINDOW_FRAMES), dtype=np.float32)
                    tail_take = min(WINDOW_FRAMES - PAD_RIGHT, z_real.shape[2])
                    w_tail[:, :, 0, :tail_take] = z_real[:, :, -tail_take:]
                    calib_windows.append({"z_chunk": w_tail})

        class RealZCalibReader(CalibrationDataReader):
            def __init__(self, items):
                self.items = items
                self.idx = 0

            def get_next(self):
                if self.idx >= len(self.items):
                    return None
                it = self.items[self.idx]
                self.idx += 1
                return it

        pre_changed = qnn_preprocess_model(hifigan_fp32_tmp, hifigan_pre_tmp)
        qdq_input = hifigan_pre_tmp if (pre_changed and os.path.exists(hifigan_pre_tmp)) else hifigan_fp32_tmp
        qnn_cfg = get_qnn_qdq_config(
            qdq_input,
            RealZCalibReader(calib_windows),
            activation_type=QuantType.QUInt16,
            weight_type=QuantType.QInt8,
            per_channel=True,
        )
        quantize(qdq_input, hifigan_path, qnn_cfg)

        s_fp32 = ort.InferenceSession(hifigan_fp32_tmp, providers=["CPUExecutionProvider"])
        s_qdq = ort.InferenceSession(hifigan_path, providers=["CPUExecutionProvider"])
        ref_w = s_fp32.run(None, calib_windows[min(1, len(calib_windows) - 1)])[0].reshape(-1)
        qdq_w = s_qdq.run(None, calib_windows[min(1, len(calib_windows) - 1)])[0].reshape(-1)
        snr_db = 10.0 * math.log10((float(np.mean(ref_w ** 2)) + 1e-12) / (float(np.mean((ref_w - qdq_w) ** 2)) + 1e-12))
        del s_fp32, s_qdq
        for tmp_f in (hifigan_fp32_tmp, hifigan_pre_tmp):
            if os.path.exists(tmp_f):
                os.remove(tmp_f)

        # Pack prompts_and_tables.bin + metadata.json + symbols_v2.json
        arrays_to_pack = [
            ("is_zh_sym", is_zh_sym.astype(np.int32)),
            ("prompts_ja", prompts_ja[0].cpu().numpy().astype(np.int32)),
            ("ref_x_ja", np.ascontiguousarray(ref_x_ja, dtype=np.float32)),
            ("prompt_pos_ja", np.ascontiguousarray(prompt_pos_ja, dtype=np.float32)),
            ("prompts_zh", prompts_zh[0].cpu().numpy().astype(np.int32)),
            ("ref_x_zh", np.ascontiguousarray(ref_x_zh, dtype=np.float32)),
            ("prompt_pos_zh", np.ascontiguousarray(prompt_pos_zh, dtype=np.float32)),
            ("text_emb_fused", np.ascontiguousarray(text_emb_fused, dtype=np.float32)),
            ("text_pe", np.ascontiguousarray(text_pe, dtype=np.float32)),
            ("audio_emb_w", np.ascontiguousarray(audio_emb_w, dtype=np.float32)),
            ("audio_pe", np.ascontiguousarray(audio_pe, dtype=np.float32)),
        ]
        bin_path = os.path.join(out_dir, "prompts_and_tables.bin")
        table_index = {}
        offset = 0
        with open(bin_path, "wb") as bf:
            for k_name, arr in arrays_to_pack:
                raw = arr.tobytes(order="C")
                table_index[k_name] = {
                    "offset": offset, "bytes": len(raw),
                    "shape": list(arr.shape), "dtype": str(arr.dtype),
                }
                bf.write(raw)
                offset += len(raw)
                if offset % 8 != 0:
                    pad = 8 - (offset % 8)
                    bf.write(b"\x00" * pad)
                    offset += pad

        with open(os.path.join(out_dir, "symbols_v2.json"), "w", encoding="utf-8") as sf:
            json.dump(sym_map, sf, indent=2, ensure_ascii=False)

        eos_id = int(raw_t2s.model.EOS)
        early_stop_num = int(50 * raw_t2s.config["data"]["max_sec"])
        text_x_scale = float(raw_t2s.model.ar_text_position.x_scale)
        text_alpha = float(raw_t2s.model.ar_text_position.alpha.detach().item())
        audio_x_scale = float(raw_t2s.model.ar_audio_position.x_scale)
        audio_alpha = float(raw_t2s.model.ar_audio_position.alpha.detach().item())

        metadata = {
            "format": "v3_onnx_npu",
            "model_name": clean_name,
            "version": ver,
            "sample_rate": SAMPLE_RATE,
            "hop_length": HOP_LENGTH,
            "window_frames": WINDOW_FRAMES,
            "pad_left": PAD_LEFT,
            "pad_right": PAD_RIGHT,
            "xfade_frames": XFADE_FRAMES,
            "first_core_frames": FIRST_CORE_FRAMES,
            "top_k": 15,
            "top_p": 0.6,
            "temperature": float(temperature),
            "noise_scale": float(noise_scale),
            "has_dual_prompt": has_dual,
            "eos_id": eos_id,
            "early_stop_num": early_stop_num,
            "text_x_scale": text_x_scale,
            "text_alpha": text_alpha,
            "audio_x_scale": audio_x_scale,
            "audio_alpha": audio_alpha,
            "w8a16_snr_db": round(snr_db, 2),
            "tables": table_index,
            "export_time": time.strftime("%Y-%m-%d %H:%M:%S"),
        }
        with open(os.path.join(out_dir, "metadata.json"), "w", encoding="utf-8") as mf:
            json.dump(metadata, mf, indent=2, ensure_ascii=False)

        # [5/5] PC end-to-end streaming verification + preview WAVs
        report(0.80, f"[5/5] 正在验证端到端流式合成并生成中/日试听音频 (声码器 W8A16 SNR={snr_db:.1f} dB)...")
        so = ort.SessionOptions()
        so.intra_op_num_threads = 4
        so.graph_optimization_level = ort.GraphOptimizationLevel.ORT_ENABLE_ALL
        sess_t2s = ort.InferenceSession(t2s_int8_path, sess_options=so, providers=["CPUExecutionProvider"])
        sess_enc = ort.InferenceSession(enc_flow_path, sess_options=so, providers=["CPUExecutionProvider"])
        sess_dec = ort.InferenceSession(hifigan_path, sess_options=so, providers=["CPUExecutionProvider"])

        tables_mem = {k: arr for k, arr in arrays_to_pack}
        tables_mem.update({
            "has_dual_prompt": has_dual, "eos_id": eos_id, "early_stop_num": early_stop_num,
            "text_x_scale": text_x_scale, "text_alpha": text_alpha,
            "audio_x_scale": audio_x_scale, "audio_alpha": audio_alpha,
        })

        zh_ids, _ = get_phones_zero_bert("你好，今天天气真不错，我们一起去玩吧！", "zh")
        wav_zh, ttfa_zh, tot_zh, _ = stream_synthesize_ort(sess_t2s, sess_enc, sess_dec, tables_mem, zh_ids, 15, 0.6, temperature, 1.0)
        zh_wav_path = os.path.join(out_dir, "verify_stream_zh.wav")
        soundfile.write(zh_wav_path, wav_zh, SAMPLE_RATE)

        ja_ids, _ = get_phones_zero_bert("こんにちは、今日はいい天気ですね。一緒に遊びましょう！", "ja")
        wav_ja, ttfa_ja, tot_ja, _ = stream_synthesize_ort(sess_t2s, sess_enc, sess_dec, tables_mem, ja_ids, 15, 0.6, temperature, 1.25)
        ja_wav_path = os.path.join(out_dir, "verify_stream_ja.wav")
        soundfile.write(ja_wav_path, wav_ja, SAMPLE_RATE)

        del sess_t2s, sess_enc, sess_dec

        if tmp_blended_pth and os.path.exists(tmp_blended_pth):
            os.remove(tmp_blended_pth)

        zip_path = None
        if make_zip:
            report(0.90, f"正在打包手机端免 ADB 导入包 {clean_name}_npu.zip ...")
            zip_path = package_npu_zip(out_dir, clean_name)

        adb_msg = ""
        if push_adb:
            adb_msg = adb_push_npu_dir(out_dir, clean_name, progress_cb=progress_cb)

        tot_mb = sum(
            os.path.getsize(os.path.join(out_dir, f))
            for f in ("t2s_int8.onnx", "vits_enc_flow.onnx", "hifigan_dec.onnx", "prompts_and_tables.bin")
        ) / 1048576.0

        report(1.0, f"✅ 导出完成！模型包大小 {tot_mb:.1f} MB | NPU 声码器 SNR={snr_db:.1f} dB")
        return {
            "model_name": clean_name,
            "version": ver,
            "out_dir": out_dir,
            "zip_path": zip_path,
            "size_mb": round(tot_mb, 1),
            "snr_db": round(snr_db, 1),
            "verify_zh_wav": zh_wav_path,
            "verify_ja_wav": ja_wav_path,
            "adb_msg": adb_msg,
        }
    finally:
        os.chdir(prev_cwd)


def main():
    parser = argparse.ArgumentParser(description="SoVITS-TTS Universal GPT-SoVITS -> Android QNN NPU Exporter")
    parser.add_argument("--gpt-sovits-dir", type=str, default=None, help="Path to GPT-SoVITS root (auto-detected if omitted)")
    parser.add_argument("--name", type=str, required=True, help="Output character model name")
    parser.add_argument("--gpt", type=str, required=True, help="Path to GPT .ckpt")
    parser.add_argument("--sovits", type=str, required=True, help="Path to SoVITS .pth (v2Pro or v2ProPlus)")
    parser.add_argument("--ref-audio", type=str, required=True, help="Path to reference audio (3-10s)")
    parser.add_argument("--ref-text", type=str, required=True, help="Exact transcript of reference audio")
    parser.add_argument("--lang", type=str, default="ja", choices=["ja", "zh", "en"], help="Reference audio language")
    parser.add_argument("--ref-audio-zh", type=str, default=None, help="Optional Mandarin prompt audio")
    parser.add_argument("--ref-text-zh", type=str, default=None, help="Optional Mandarin prompt transcript")
    parser.add_argument("--version", type=str, default="auto", choices=["auto", "v2Pro", "v2ProPlus"])
    parser.add_argument("--temperature", type=float, default=0.55)
    parser.add_argument("--noise-scale", type=float, default=0.28)
    parser.add_argument("--blend-base", type=float, default=0.25, help="Pure-studio fullband base blend ratio (0..0.5, default 0.25)")
    parser.add_argument("--no-zip", action="store_true", help="Skip generating *_npu.zip")
    parser.add_argument("--push", action="store_true", help="Push directly to connected phone via ADB")
    args = parser.parse_args()

    res = export_model_to_npu(
        model_name=args.name,
        gpt_ckpt=args.gpt,
        sovits_pth=args.sovits,
        ref_audio=args.ref_audio,
        ref_text=args.ref_text,
        ref_lang=args.lang,
        ref_audio_zh=args.ref_audio_zh,
        ref_text_zh=args.ref_text_zh,
        version=args.version,
        temperature=args.temperature,
        noise_scale=args.noise_scale,
        blend_base=args.blend_base,
        make_zip=not args.no_zip,
        push_adb=args.push,
        gpt_sovits_dir=args.gpt_sovits_dir,
    )
    print(json.dumps(res, indent=2, ensure_ascii=False))


if __name__ == "__main__":
    main()
