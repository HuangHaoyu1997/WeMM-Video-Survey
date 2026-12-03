#!/usr/bin/env python3
"""
WeMM-Video 技术解析 PDF 生成脚本

设计说明：
1. 内容与排版分离：所有文字、表格、流程图、提示框均集中在前半部分的
   `DOC_META` 和 `CHAPTERS` 数据结构中，方便后续直接增删章节或修改内容。
2. 跨平台中文字体自动检测：优先加载系统可用的 TrueType 中文字体（Linux / macOS / Windows），
   若未找到则自动回退到 ReportLab 内置 CID 中文字体（STSong-Light）。

依赖安装：
    pip install reportlab

运行方式：
    python3 generate_wemm_video_pdf.py
    python3 generate_wemm_video_pdf.py -o custom_output.pdf
"""

from __future__ import annotations

import argparse
from pathlib import Path
from typing import Any

from reportlab.lib import colors
from reportlab.lib.enums import TA_CENTER, TA_JUSTIFY, TA_LEFT
from reportlab.lib.pagesizes import A4
from reportlab.lib.styles import ParagraphStyle, getSampleStyleSheet
from reportlab.lib.units import mm
from reportlab.pdfbase import pdfmetrics
from reportlab.pdfbase.cidfonts import UnicodeCIDFont
from reportlab.pdfbase.ttfonts import TTFont
from reportlab.platypus import (
    HRFlowable,
    KeepTogether,
    ListFlowable,
    ListItem,
    Paragraph,
    Preformatted,
    SimpleDocTemplate,
    Spacer,
    Table,
    TableStyle,
)

# =============================================================================
# 第一部分：文档内容配置区（直接修改此处即可更新 PDF 内容）
#
# 支持的 block 类型：
#   - {"type": "subsection", "title": "..."}
#   - {"type": "paragraph", "text": "..."}   (支持 <b>加粗</b>、<code>代码</code>)
#   - {"type": "bullets", "items": ["...", ...]}
#   - {"type": "table", "headers": [...], "rows": [[...], ...], "col_widths": [...] (可选，单位比例)}
#   - {"type": "code", "title": "..." (可选), "text": "..."}
#   - {"type": "callout", "title": "...", "text": "..."}
# =============================================================================

DOC_META = {
    "title": "WeMM-Video 技术解析笔记",
    "subtitle": "按模型结构与实测拆解：视频采样与分辨率、音频链路、混合注意力、显存算力与部署实测",
    "meta_lines": [
        "参考依据：arXiv:2611.26409（WeMM-Video 技术报告）、官方开源代码 Tencent/WeMM-Video 及 Colab T4 实测",
        "当前范围：架构概览、视频抽帧与 total_pixels 机制、音频全链路与参数拆解、音视频交错编排与 3D M-RoPE、混合注意力与显存/3090 估算、4B 实测与避坑",
    ],
    "header_text": "WeMM-Video 技术解析笔记",
    "footer_left": "WeMM-Video Technical Notes",
}

CHAPTERS: list[dict[str, Any]] = [
    # -------------------------------------------------------------------------
    # 第 1 章：模型整体架构概览
    # -------------------------------------------------------------------------
    {
        "title": "1. 模型整体架构概览",
        "blocks": [
            {
                "type": "paragraph",
                "text": (
                    "WeMM-Video 是腾讯微信视觉团队开源的中英双语全模态（Omni-Modal）视频理解与推理模型家族，"
                    "整体架构借鉴自 <b>video-SALMONN 2</b>，支持文本、图像、音频、纯视频以及带音轨视频输入，"
                    "并支持 Instruct（直接回答）与 Thinking（显式多步推理）双模式输出。"
                ),
            },
            {
                "type": "table",
                "headers": ["模型版本", "参数形态", "语言与视觉主干", "LLM Hidden Size", "音频模块结构"],
                "rows": [
                    ["WeMM-Video-2B", "Dense", "Qwen3.5-2B", "2048", "Whisper (637M) + Q-Former (425M) + Linear"],
                    ["WeMM-Video-4B", "Dense", "Qwen3.5-4B", "2560", "Whisper (637M) + Q-Former (425M) + Linear"],
                    ["WeMM-Video-9B", "Dense", "Qwen3.5-9B", "4096", "Whisper (637M) + Q-Former (425M) + Linear"],
                    ["WeMM-Video-35B-A3B", "MoE (激活 3B)", "Qwen3.6-35B-A3B", "2048", "Whisper (637M) + Q-Former (425M) + Linear"],
                ],
                "col_widths": [0.21, 0.14, 0.19, 0.15, 0.31],
            },
            {
                "type": "paragraph",
                "text": (
                    "在模块化划分上，WeMM-Video 由三大部分组成：（1）<b>视觉分支</b>，直接保留 Qwen3.5 / Qwen3.6 原生视觉编码器与投影层；"
                    "（2）<b>音频分支</b>，采用初始化自 Qwen2.5-Omni 的 Whisper Encoder、Window-level Q-Former 与线性投影层；"
                    "（3）<b>语言主干（LLM）</b>，将带有显式文本时间戳的视觉 token 与音频 token 按时间顺序交错拼接后，统一输入主干完成跨模态融合与自回归生成。"
                ),
            },
        ],
    },
    # -------------------------------------------------------------------------
    # 第 2 章：输入预处理与采样策略（max_frames 机制）
    # -------------------------------------------------------------------------
    {
        "title": "2. 输入预处理与采样策略（max_frames 机制）",
        "blocks": [
            {
                "type": "paragraph",
                "text": (
                    "对于视频输入，WeMM-Video 在 checkpoint 的 <code>processor_config.json</code>（<code>wemm_defaults</code>）中提供了一组默认采样与像素预算参数，"
                    "并通过共享策略模块 <code>wemm_video_policy.py</code> 在 Transformers、vLLM、SGLang 与 Native 运行时之间保持一致。"
                ),
            },
            {
                "type": "table",
                "headers": ["参数名", "默认值", "作用说明"],
                "rows": [
                    ["fps", "2.0", "目标采样帧率（每秒采样帧数）"],
                    ["min_frames", "4", "采样帧数下限（受代码约束 >= 2）"],
                    ["max_frames", "128", "单段视频采样帧数上限（默认上限，非写死极值）"],
                    ["total_pixels", "25,165,824", "整段视频共享的总像素预算"],
                    ["min_pixels", "4,096", "单帧最小像素下限"],
                ],
                "col_widths": [0.22, 0.20, 0.58],
            },
            {
                "type": "subsection",
                "title": "2.1 max_frames 有没有最大值？",
            },
            {
                "type": "callout",
                "title": "核心结论",
                "text": (
                    "模型与处理器代码层面<b>没有写死的固定最大值</b>；实际可设定的上限由“代码合法性校验 + 服务端可选硬封顶 + 上下文长度/显存软约束”三层共同决定。"
                ),
            },
            {
                "type": "bullets",
                "items": [
                    (
                        "<b>代码与处理器层（无写死上限）：</b>在 <code>wemm_video_policy.py</code> 的 <code>resolve_video_options()</code> 中，"
                        "仅要求 <code>max_frames</code> 为正整数且满足 <code>2 <= min_frames <= max_frames</code>。"
                        "实际采样帧数还受原视频总帧数 <code>total_frames</code> 限制，并按时间配对（<code>temporal_patch_size = 2</code>）向下取偶数："
                        "<code>upper = min(max_frames, total_frames) // 2 * 2</code>。"
                    ),
                    (
                        "<b>服务端可选硬封顶（<code>max_allowed_frames</code>）：</b>部署侧可在服务端配置不可被单次请求覆盖的安全上限 <code>max_allowed_frames</code>。"
                        "只有当服务端显式配置了该值时，请求中的 <code>max_frames</code> 或 <code>num_frames</code> 超限才会触发 <code>ValueError</code>；默认不配置。"
                        "另外，对于预采样的 ZIP 帧包输入，vLLM 连接器会将上限锁定为默认 <code>max_frames</code> 与 <code>max_allowed_frames</code> 的较小值。"
                    ),
                    (
                        "<b>上下文长度与显存（软上限）：</b>模型配置的最大位置编码长度为 <code>max_position_embeddings = 262,144</code>（256K tokens），"
                        "而官方推理启动示例通常设为 <code>--max-model-len 65536</code>（64K）。视觉 token + 音频 token（10 tokens/s）+ 文本/时间戳 token 总和不可超出上下文窗口。"
                    ),
                    (
                        "<b>像素预算摊薄效应：</b>若不同步调大 <code>total_pixels</code>，单纯提高 <code>max_frames</code> 会将同一份像素预算平摊到更多帧上（单帧分辨率降低），"
                        "不会使视觉 token 无限膨胀，但解码内存与显存占用仍会随帧数上升。"
                    ),
                ],
            },
            {
                "type": "subsection",
                "title": "2.2 抽帧方式：纯均匀抽帧（无关键帧检测）",
            },
            {
                "type": "paragraph",
                "text": (
                    "源码 <code>wemm_video_policy.py</code> 的 <code>video_frame_count()</code> 与 <code>wemm_media.py</code> 的 <code>decode_video()</code> "
                    "采用<b>等间距均匀抽帧</b>，不做镜头切换或关键帧检测：先计算期望帧数 <code>desired = duration × fps</code>"
                    "（若显式传入 <code>num_frames</code> 则优先使用），再截断至 <code>[min_frames, max_frames]</code> 并向下对齐为偶数"
                    "（匹配 <code>temporal_patch_size = 2</code>），最后用 <code>np.linspace(0, total_frames - 1, count, dtype=int)</code> "
                    "在整段视频中均匀取帧。例如 430.8 秒视频在 <code>max_frames=32</code> 下约每 13.9 秒抽 1 帧，打包为 16 个时间片。"
                ),
            },
            {
                "type": "subsection",
                "title": "2.3 动态分辨率降采样与视觉 Token 计算公式",
            },
            {
                "type": "paragraph",
                "text": (
                    "视觉编码器（<code>video_preprocessor_config.json</code>）配置为 <code>patch_size = 16</code>、"
                    "<code>merge_size = 2</code>、<code>temporal_patch_size = 2</code>。每 <b>2 帧</b>合并为 1 个时间片，"
                    "空间上每 16×16 像素切 1 个 patch 再经 2×2 Spatial Merge，因此<b>每 32×32 = 1,024 像素（针对每 2 帧）对应 1 个视觉 token</b>。"
                    "系统会依据 <code>total_pixels</code> 对原视频保持宽高比等比缩放，并将缩放后的宽、高均对齐到 <b>32 的整数倍</b>。"
                ),
            },
            {
                "type": "code",
                "title": "动态分辨率与视觉 Token 计算公式（video_resize_size）",
                "text": (
                    "1. 单帧像素上限（total_pixels 按 num_frames/2 个时间片平分）：\n"
                    "   per_frame_max_pixels = max( min(768 × 32^2, total_pixels / (num_frames / 2)), min_pixels × 1.05 )\n"
                    "   （单帧硬上限 768 × 1024 = 786,432 像素，16:9 下约 1152×640）\n\n"
                    "2. 等比缩放 + 对齐到 32 的倍数：\n"
                    "   缩放比例 s = sqrt(per_frame_max_pixels / (H_orig × W_orig))\n"
                    "   H, W 为最接近 (H_orig × s, W_orig × s) 且满足 H×W <= per_frame_max_pixels 的 32 的倍数\n\n"
                    "3. 视觉总 Token 数：\n"
                    "   visual_tokens = (num_frames / 2) × (H / 32) × (W / 32)   （平均每帧约 H×W / 2048 tokens）"
                ),
            },
            {
                "type": "table",
                "headers": ["参数组合（以 1920×1080 视频为例）", "单帧像素上限", "缩放后分辨率", "每时间片(2帧) Token", "总视觉 Token"],
                "rows": [
                    ["低预算省显存：32 帧, total_pixels=262,144", "16,384 px", "160 × 96", "5 × 3 = 15", "16 × 15 = 240"],
                    ["中等清晰度：32 帧, total_pixels=3,604,480", "225,280 px", "640 × 352", "20 × 11 = 220", "16 × 220 = 3,520"],
                    ["默认预算 + 32 帧：total_pixels=25,165,824", "786,432 px (触顶)", "1152 × 640", "36 × 20 = 720", "16 × 720 = 11,520"],
                    ["默认预算 + 128 帧：total_pixels=25,165,824", "393,216 px", "832 × 448", "26 × 14 = 364", "64 × 364 = 23,296"],
                ],
                "col_widths": [0.33, 0.16, 0.16, 0.17, 0.18],
            },
            {
                "type": "subsection",
                "title": "2.4 为何设计全局 total_pixels？以及看字/图表的调参方法",
            },
            {
                "type": "bullets",
                "items": [
                    "<b>锁死视觉总 Token 上限（防 OOM）：</b>由于每 1,024 像素对应 1 个视觉 token，<code>total_pixels / 1024</code> 直接等价于单段视频的最大视觉 Token 预算。线上服务（vLLM / SGLang）无论遇到 5 秒短片还是 10 分钟长片，都能严格控住上下文与显存上限。",
                    "<b>自动做时空清晰度权衡：</b>短视频帧数少，自动将预算分配到单帧以获得最高 1152×640 的高清晰度；长视频帧数多，自动适度降分辨率换取更长的时间覆盖，无需用户按视频长短手动改分辨率。",
                    "<b>兼容多种宽高比：</b>相比固定“长边=720”（方屏 720×720 的 token 数是横屏 720×405 的近 1.8 倍），按像素面积预算可让横屏 16:9、竖屏 9:16、方屏 1:1 消耗几乎一致的算力。",
                    "<b>需要固定单帧清晰度（看 PPT / 字幕 / 图表）时：</b>可按心算公式 <code>total_pixels ≈ (num_frames / 2) × (目标宽 × 目标高)</code> 设置；或保持默认 <code>total_pixels = 25,165,824</code>，再额外传入 <code>max_pixels</code> 锁定单帧上限（如 <code>262,144</code> ≈ 640×384，<code>524,288</code> ≈ 960×544），即可避免长视频把画面压糊。",
                ],
            },
        ],
    },
    # -------------------------------------------------------------------------
    # 第 3 章：音频编码链路（从视频音轨到音频 Token）
    # -------------------------------------------------------------------------
    {
        "title": "3. 音频编码链路（从视频音轨到音频 Token）",
        "blocks": [
            {
                "type": "paragraph",
                "text": (
                    "当输入为带音轨的视频（Transformers 中使用 <code>video_audio</code> 类型，或 OpenAI 兼容接口中设置 <code>use_audio: true</code>）时，"
                    "音频路独立完成从原始容器音轨到 LLM 输入空间音频 token embedding 的完整变换，最终以精确 <b>10 tokens/秒</b> 的速率输出。"
                ),
            },
            {
                "type": "code",
                "title": "音频链路端到端维度变化",
                "text": (
                    "视频容器音轨 (TorchCodec / FFmpeg 解码)\n"
                    "  └─ 16 kHz, mono, float32 原始波形 (保留 float32，不做 PCM16 往返)\n"
                    "      └─ 不足 1s 末尾补零至 16,000 samples，按 30s (480,000 samples) 无重叠切分为 S 段\n"
                    "          └─ WhisperFeatureExtractor (n_fft=400, hop=160, 128 Mel) ──▶ [S, 128, 3000]\n"
                    "              └─ Conv1 + Conv2 (stride=2) + 冻结正弦位置编码 + 32L Whisper Encoder\n"
                    "                 ──▶ [S, 1500, 1280]  (50 Hz，每帧 20 ms)\n"
                    "              └─ F.unfold (window=0.1s=5帧, stride=0.1s=5帧) ──▶ [S×300, 5, 1280]\n"
                    "                  └─ 2L Window-level Q-Former (query_length=1, hidden=4104)\n"
                    "                     ──▶ [S×300, 1, 4104]\n"
                    "                  └─ audio_proj (Linear: 4104 → D_llm) ──▶ [S×300, D_llm]  (10 tokens/s)"
                ),
            },
            {
                "type": "subsection",
                "title": "3.1 音轨检测、解码与 30 秒分块",
            },
            {
                "type": "bullets",
                "items": [
                    "<b>音轨检测：</b>服务端在开启 <code>use_audio=True</code> 时，先使用 <code>ffprobe</code> 检查视频容器是否存在音频流；若无音轨则自动回退为纯视频模式。",
                    "<b>波形解码：</b>优先使用 TorchCodec <code>AudioDecoder</code>（失败时回退到 <code>ffmpeg</code> 管道输出 <code>pcm_f32le</code>），统一转换为 <b>16,000 Hz、单声道、float32</b> 波形，并校验非空且全为有限值。",
                    "<b>与独立音频的精度差异：</b>独立音频文件在流程中会经过一次 PCM16 WAV 量化往返（<code>pcm16=True</code>），而<b>视频内嵌音轨直接保留解码后的 float32 样本</b>（<code>pcm16=False</code> / <code>preserve_float32=True</code>），不做峰值归一化或截断。",
                    "<b>补零与切块：</b>记录原始时长 <code>audio_duration = num_samples / 16000</code>；若总长度不足 1 秒（16,000 samples），末尾补零至 1 秒；随后按固定 <b>30 秒（480,000 samples）</b>无重叠切分为 <code>S</code> 段。",
                ],
            },
            {
                "type": "subsection",
                "title": "3.2 Log-Mel 频谱特征提取",
            },
            {
                "type": "paragraph",
                "text": (
                    "对每个 30 秒 chunk 调用 <code>WhisperFeatureExtractor</code>（<code>sampling_rate=16000</code>、<code>n_fft=400</code>、<code>hop_length=160</code>、"
                    "<code>num_mel_bins=128</code>、<code>chunk_length=30</code>、<code>padding='max_length'</code>）。"
                    "不足 30 秒的末尾段在此时补零至 30 秒，每段输出固定 <code>[128, 3000]</code>（100 帧/秒 × 30 秒），拼接为 <code>[S, 128, 3000]</code>。"
                    "在 vLLM 推理阶段，为防止长音频 OOM，按 <code>batch_size = 32</code> 个 30 秒段分批送入音频编码器。"
                ),
            },
            {
                "type": "subsection",
                "title": "3.3 Whisper Audio Encoder",
            },
            {
                "type": "bullets",
                "items": [
                    "<b>卷积下采样：</b><code>conv1: Conv1d(128→1280, k=3, s=1, p=1) + GELU</code> 保持 3000 帧；<code>conv2: Conv1d(1280→1280, k=3, s=2, p=1) + GELU</code> 将时间维 2 倍下采样至 <b>1500 帧</b>（50 Hz，每帧 20 ms）。",
                    "<b>位置编码：</b>转置为 <code>[B, 1500, 1280]</code> 后叠加固定的正弦位置编码（<code>max_source_positions=1500</code>，冻结不训练）。",
                    "<b>Transformer 编码：</b>经过 <b>32 层</b> Whisper Encoder Layer（<code>d_model=1280</code>, <code>20 heads</code>, <code>ffn_dim=5120</code>, GELU；其中 <code>k_proj</code> 无 bias）与末端 <code>LayerNorm(1280)</code>，输出 <code>[B, 1500, 1280]</code>。",
                ],
            },
            {
                "type": "subsection",
                "title": "3.4 Window-level Q-Former 时间压缩",
            },
            {
                "type": "bullets",
                "items": [
                    "<b>0.1 秒滑动切窗：</b>全系列配置 <code>second_per_window = 0.1</code>、<code>second_stride = 0.1</code>。利用 <code>F.unfold</code> 在 1500 帧上按窗口大小 <code>kernel = round(1500 × 0.1 / 30) = 5</code> 帧、步长 <code>stride = 5</code> 帧切分，每 30 秒段得到 <b>300 个无重叠窗口</b>，重塑为 <code>[B×300, 5, 1280]</code>。",
                    "<b>Query 聚合：</b>采用 2 层带 Cross-Attention 的 BERT 结构（<code>hidden_size=4104</code>, <code>12 heads</code>, <code>intermediate_size=12288</code>, <code>encoder_width=1280</code>, <code>cross_attention_freq=1</code>）。每个 0.1 秒窗口配 <b>1 个可学习 Query Token</b>（<code>query_length=1</code>），通过 Cross-Attention 将 5 帧特征压缩为 <code>[B×300, 1, 4104]</code>。",
                ],
            },
            {
                "type": "subsection",
                "title": "3.5 Linear Projector 与尾部 Padding 处理",
            },
            {
                "type": "paragraph",
                "text": (
                    "Q-Former 输出经单层线性投影 <code>audio_proj: Linear(4104 → out_hidden_size)</code> 映射至 LLM 隐藏维，重塑并展平为 <code>[S×300, D_llm]</code>。"
                    "需要注意：即使视频最后一段不足 30 秒，编码器仍按整段输出 300 个音频 token（总音频 token 数恒为 300 的整数倍），不在编码阶段截断；"
                    "后续构建交错序列时，系统依据 <code>audio_duration</code> 与视频时间步边界将音频 token 切分后填入各时间步的 <code>&lt;|audio_pad|&gt;</code>（id <code>248076</code>）占位符，尾部 padding 对应的音频 token 归入最后一个时间步。"
                ),
            },
        ],
    },
    # -------------------------------------------------------------------------
    # 第 4 章：音频模块参数量精确拆解
    # -------------------------------------------------------------------------
    {
        "title": "4. 音频模块参数量精确拆解",
        "blocks": [
            {
                "type": "paragraph",
                "text": (
                    "基于官方各尺寸模型的 <code>config.json</code> 与源码定义（<code>wemm_whisper.py</code>、<code>wemm_bert.py</code>），"
                    "音频路三大子模块的精确参数量汇总如下。按 BF16（2 字节/参数）折算为 2.14–2.16 GB，与 Hugging Face 官方发布的 <code>audio.gguf</code> 体积完全吻合。"
                ),
            },
            {
                "type": "table",
                "headers": ["子模块", "2B / 35B-A3B", "4B", "9B", "备注"],
                "rows": [
                    ["Whisper Encoder", "636.97 M\n(636,968,960)", "636.97 M", "636.97 M", "不含冻结正弦位置编码为 635.05 M"],
                    ["Window-level Q-Former", "425.01 M\n(425,006,088)", "425.01 M", "425.01 M", "含 q_tokens (4,104)，无词表嵌入与 pooler"],
                    ["Linear Projector", "8.41 M\n(8,407,040)", "10.51 M\n(10,508,800)", "16.81 M\n(16,814,080)", "Linear(4104 → 2048 / 2560 / 4096)"],
                    ["音频模块总计", "1.070 B\n(1,070,382,088)", "1.072 B\n(1,072,483,848)", "1.079 B\n(1,078,789,128)", "BF16 体积约 2.141 / 2.145 / 2.158 GB"],
                ],
                "col_widths": [0.22, 0.19, 0.17, 0.17, 0.25],
            },
            {
                "type": "subsection",
                "title": "4.1 各子模块逐层参数构成",
            },
            {
                "type": "bullets",
                "items": [
                    (
                        "<b>Whisper Encoder（636,968,960）：</b>"
                        "<code>conv1</code> 492,800 + <code>conv2</code> 4,916,480 + 冻结 <code>embed_positions</code> 1,920,000 + "
                        "32 层编码层 629,637,120（每层 19,676,160，其中 <code>k_proj</code> 无 bias）+ 末端 <code>layer_norm</code> 2,560。"
                    ),
                    (
                        "<b>Window-level Q-Former（425,006,088）：</b>"
                        "<code>q_tokens</code> 4,104 + <code>embeddings.LayerNorm</code> 8,208 + 2 层 <code>BertLayer</code> 424,993,776。"
                        "每层 212,496,888 参数由三部分组成：Self-Attention 67,395,888 + Cross-Attention 44,216,496 + Query FFN（<code>4104→12288→4104</code>）100,884,504。"
                    ),
                    (
                        "<b>Linear Projector（<code>audio_proj</code>）：</b>"
                        "单层带偏置全连接 <code>4104 × out_hidden_size + out_hidden_size</code>，"
                        "对应 2B/35B-A3B（2048）为 8,407,040，4B（2560）为 10,508,800，9B（4096）为 16,814,080。"
                    ),
                ],
            },
        ],
    },
    # -------------------------------------------------------------------------
    # 第 5 章：架构设计深度讨论（Whisper vs Q-Former & 对齐 vs 融合）
    # -------------------------------------------------------------------------
    {
        "title": "5. 架构设计深度讨论（Whisper vs Q-Former）",
        "blocks": [
            {
                "type": "subsection",
                "title": "5.1 同为 Transformer，二者的分工差异",
            },
            {
                "type": "table",
                "headers": ["对比维度", "Whisper Encoder (637M)", "Window-level Q-Former (425M)"],
                "rows": [
                    ["核心职责", "全局声学理解与语音/环境音特征提取", "时间维 5 倍压缩 + 声学到语义空间非线性映射"],
                    ["注意力机制", "全序列 Self-Attention", "局部窗口 Cross-Attention（Query 查音频帧）"],
                    ["时间感受野", "完整 30 秒（1500 帧全局交互）", "单个 0.1 秒窗口（5 帧，跨窗口完全独立）"],
                    ["时间分辨率", "100 Hz → 50 Hz", "50 Hz → 10 Hz（5 帧压成 1 token）"],
                    ["初始化来源", "继承自 Qwen2.5-Omni 预训练权重", "从头训练的模态对齐器（Aligner）"],
                ],
                "col_widths": [0.20, 0.40, 0.40],
            },
            {
                "type": "subsection",
                "title": "5.2 为什么不能去掉 Whisper，只留或扩大 Q-Former？",
            },
            {
                "type": "bullets",
                "items": [
                    "<b>时间感受野崩塌：</b>Window-level Q-Former 按 0.1 秒独立切窗，跨窗口无交互。若去掉 Whisper 直接输入 100 ms 原始 Mel 频谱，连完整音节（通常 200–400 ms）都无法覆盖，更无法进行长时语境建模、说话人分辨与抗噪。若将其改为 30 秒全局 Self-Attention，则等同于从头重造一个 Whisper。",
                    "<b>丢失大规模预训练先验：</b>Whisper 继承了 Qwen2.5-Omni 在海量音频数据上习得的强声学表征；去掉后从零训练的成本与难度极高。",
                ],
            },
            {
                "type": "subsection",
                "title": "5.3 为什么不去掉 Q-Former，改用扩大 Whisper + 简单下采样？",
            },
            {
                "type": "paragraph",
                "text": (
                    "“Whisper + 步长卷积/平均池化 + MLP”在业界确实是可行路线（如 Qwen2.5-Omni、MiniCPM-o）。"
                    "WeMM-Video 仍保留 Q-Former 而非简单下采样，主要出于四点工程与训练考量："
                ),
            },
            {
                "type": "bullets",
                "items": [
                    "<b>Stage 1 冻结对齐的高容量翻译器：</b>预训练 Stage 1 同时冻结 Whisper 与 LLM，仅训练 Q-Former + <code>audio_proj</code>。若仅有 8–16M 的单层 Linear，在两侧冻结时表达能力不足；425M 的宽 Q-Former 提供了充足的非线性适配容量。",
                    "<b>内容自适应压缩：</b>相比固定权重的平均池化或卷积，Cross-Attention 允许 Query 根据声学内容动态分配 0.1 秒内 5 帧的聚合权重。",
                    "<b>计算量（FLOPs）更划算：</b>扩大 32 层 Whisper 会在 1500 帧（50 Hz）长序列上放大计算和二次注意力开销；而 Q-Former 仅 2 层、每窗 1 个 Query，只在 300 个 token（10 Hz）上做 1×5 Cross-Attention 与 FFN，推理算力开销远低于同等参数量扩展 Whisper。",
                    "<b>技术路线继承：</b>WeMM-Video 直接沿袭 <code>video-SALMONN 2</code> 的验证架构，保证了多代经验的可复用性。",
                ],
            },
            {
                "type": "subsection",
                "title": "5.4 客观权衡：结构冗余与端侧体积",
            },
            {
                "type": "callout",
                "title": "需要注意的工程取舍",
                "text": (
                    "当 <code>query_length = 1</code> 时，Q-Former 每层内部的 Self-Attention 仅对单个 token 自身执行注意力（softmax 恒等于 1，退化为线性投影加残差），"
                    "两层合计约 <b>135M</b> 参数存在一定结构冗余。同时，1.07B 的音频总参数量对 35B 模型占比很低，但在 2B 端侧模型中显存占比偏重。"
                ),
            },
            {
                "type": "subsection",
                "title": "5.5 澄清：Q-Former 的“跨模态对齐”是否接收其他模态输入？",
            },
            {
                "type": "paragraph",
                "text": (
                    "<b>不接收。</b>在 WeMM-Video 中，Q-Former 的输入只有音频特征（<code>speech_embeds</code>）与静态可学习查询向量（<code>q_tokens</code>），"
                    "BERT 原本的 <code>word_embeddings</code> 被显式置为 <code>None</code>。"
                    "这里的“跨模态对齐（Acoustic Modality Alignment）”指的是<b>将声学特征空间翻译到 LLM 的文本语义空间</b>（通过音频-文本对的语言建模损失监督）；"
                    "而视觉、音频、文本三种模态之间真正的信息交互与融合（Fusion），发生在音频 token 与视觉 token 交错输入 Qwen3.5 LLM 主干之后的 Self-Attention 层中。"
                ),
            },
        ],
    },
    # -------------------------------------------------------------------------
    # 第 6 章：多模态序列编排、混合注意力与显存/算力分析
    # -------------------------------------------------------------------------
    {
        "title": "6. 多模态序列编排、混合注意力与显存/算力分析",
        "blocks": [
            {
                "type": "subsection",
                "title": "6.1 音视频交错编排、完整 Prompt 组装与实测 Token 分布",
            },
            {
                "type": "paragraph",
                "text": (
                    "在 <code>video_audio</code> 模式下，<code>wemm_processor.py</code> 中的 <code>build_video_audio_input_ids()</code> "
                    "以 <code>grid_t = num_frames / 2</code> 个视觉时间片为时间骨架，将独立编码得到的视觉与音频 token 切分后按时间顺序交错拼接："
                    "<code>&lt;t seconds&gt;&lt;|vision_start|&gt;&lt;|video_pad|&gt;*N &lt;|audio_pad|&gt;*M_t &lt;|vision_end|&gt;</code>。"
                    "其核心编排与注入机制分为四步："
                ),
            },
            {
                "type": "bullets",
                "items": [
                    (
                        "<b>按视觉时间片切分音频（<code>_split_audio_length_for_video</code>）：</b>"
                        "先计算每个视觉时间片覆盖的物理时长 <code>second_per_grid_t = temporal_patch_size / video_fps</code>，"
                        "再除以单个音频 token 时长（<code>second_per_window = 0.1s</code>）得到每片期望分得的音频 token 数 "
                        "<code>audio_tokens_per_grid_t = second_per_grid_t / second_per_window</code>。"
                        "随后通过 <code>split_into_groups()</code> 按累积边界 <code>floor(1..grid_t-1 × audio_tokens_per_grid_t)</code> "
                        "将总长为 <code>S × 300</code> 的音频序列切成 <code>grid_t</code> 份，第 <code>t</code> 片分得 <code>M_t</code> 个 <code>&lt;|audio_pad|&gt;</code>；"
                        "最后一段 30 秒补零多出的音频 token 全部归入最后一个时间片。"
                    ),
                    (
                        "<b>显式文本时间戳计算：</b>对第 <code>t</code> 个时间片包含的 2 帧（原始帧索引 <code>left</code> 与 <code>right</code>），"
                        "取其中点物理时间 <code>frame_center_time = start_seconds + (left + right) / (2.0 × origin_video_fps)</code>，"
                        "格式化为纯文本 <code>&lt;{:.1f} seconds&gt;</code>（如 <code>&lt;0.5 seconds&gt;</code>），直接由文本 tokenizer 编为普通 token ID。"
                    ),
                    (
                        "<b>边界标签嵌套规则：</b>在 <code>video_audio</code> 模式下，音频占位符 <code>&lt;|audio_pad|&gt;</code>（id <code>248076</code>）"
                        "直接嵌套在 <code>&lt;|vision_start|&gt;</code> 与 <code>&lt;|vision_end|&gt;</code> 内部、紧跟同时间片的 <code>&lt;|video_pad|&gt;</code> 之后，"
                        "<b>不使用</b> <code>&lt;|audio_start|&gt;</code> / <code>&lt;|audio_end|&gt;</code>（该对标签仅用于纯音频模式 <code>build_audio_input_ids()</code>）。"
                    ),
                    (
                        "<b>占位符替换（Masked Scatter）：</b>进入 LLM 第一层前，文本、时间戳与特殊标签走词表 <code>embed_tokens</code>；"
                        "随后依据占位符掩码，将所有 <code>&lt;|video_pad|&gt;</code> 原地替换为视觉编码器输出的 <code>[grid_t × N, D_llm]</code>，"
                        "将所有 <code>&lt;|audio_pad|&gt;</code> 原地替换为音频分支输出的 <code>[S × 300, D_llm]</code>，拼接成统一一维向量序列送入主干完成跨模态融合。"
                    ),
                ],
            },
            {
                "type": "code",
                "title": "展开 &lt;__media__&gt; 后送入 LLM 的完整一维 Prompt 骨架（Thinking 模式）",
                "text": (
                    "<|im_start|>system\n"
                    "你是一个专业的视频内容理解专家。<|im_end|>\n"
                    "<|im_start|>user\n"
                    "<0.5 seconds><|vision_start|>[<|video_pad|> × N][<|audio_pad|> × M_0]<|vision_end|>\n"
                    "<27.4 seconds><|vision_start|>[<|video_pad|> × N][<|audio_pad|> × M_1]<|vision_end|>\n"
                    "...\n"
                    "<417.3 seconds><|vision_start|>[<|video_pad|> × N][<|audio_pad|> × M_{T-1} (含尾部padding)]<|vision_end|>\n"
                    "请用中文提炼这段视频的核心内容摘要...<|im_end|>\n"
                    "<|im_start|>assistant\n"
                    "<think>"
                ),
            },
            {
                "type": "paragraph",
                "text": (
                    "以一段 <b>7 分 11 秒（430.81 秒）</b> 的 1080p 测试视频在 <code>max_frames=32</code>、<code>total_pixels=262,144</code> 下的实测输入（共 <b>4,932 tokens</b>）为例："
                    "视频被均匀切分为 <code>grid_t = 16</code> 个时间片（每片跨度约 26.9 秒，每片含 15 个视觉 token），"
                    "4,500 个音频 token 中前 15 个时间片每片约分到 <b>~269</b> 个，第 16 个时间片承接剩余实录音频与约 192 个尾部补零 token："
                ),
            },
            {
                "type": "table",
                "headers": ["输入组成部分", "Token 数量", "占比", "计算依据"],
                "rows": [
                    ["音频 Token (&lt;|audio_pad|&gt;)", "4,500（精确）", "~91.2%", "ceil(430.81 / 30) = 15 段 × 300 tokens"],
                    ["视觉 Token (&lt;|video_pad|&gt;)", "~240–288", "~5.2%", "16 时间片 × 15~18 tokens（约 160×96）"],
                    ["时间戳与结构标签", "~120", "~2.4%", "16 组 &lt;x.x seconds&gt; 及 vision_start/end"],
                    ["提示词 + 对话模板", "~50–60", "~1.2%", "System prompt + 中文任务提示词"],
                ],
                "col_widths": [0.27, 0.16, 0.12, 0.45],
            },
            {
                "type": "subsection",
                "title": "6.2 3D M-RoPE 位置编码分配与音画同步机制",
            },
            {
                "type": "paragraph",
                "text": (
                    "WeMM-Video 复用 Qwen3.5 / Qwen3-VL 的 3D M-RoPE <code>(T, H, W)</code> 位置编码。"
                    "由于 <code>&lt;|audio_pad|&gt;</code> 被插入在 <code>&lt;|vision_start|&gt;</code> 与 <code>&lt;|vision_end|&gt;</code> 之间，"
                    "<code>wemm_processor.py</code> 的 <code>get_wemm_mrope_input_positions()</code> 对原版视觉网格扫描逻辑做了精确截断："
                ),
            },
            {
                "type": "bullets",
                "items": [
                    "<b>文本 / 时间戳 / <code>&lt;|vision_start|&gt;</code>：</b>按 1D 序列处理，三轴取相同位置值 <code>(p, p, p)</code> 逐 token 递增。",
                    "<b>连续 <code>&lt;|video_pad|&gt;</code>：</b>仅扫描至连续 <code>&lt;|video_pad|&gt;</code> 结束为止（不把随后的 <code>&lt;|audio_pad|&gt;</code> 纳入视觉网格），分配 2D 空间网格坐标：<code>T</code> 固定为起始值 <code>p_start</code>，<code>H</code>、<code>W</code> 分别按 <code>[0..grid_h/2 - 1] + p_start</code> 与 <code>[0..grid_w/2 - 1] + p_start</code> 展开。",
                    "<b>紧随其后的 <code>&lt;|audio_pad|&gt;</code> 与 <code>&lt;|vision_end|&gt;</code>：</b>退化为 1D 序列处理，从前面视觉网格的最大坐标值 <code>max + 1</code> 开始，三轴同步按 1 递增 <code>(p, p, p)</code>。",
                ],
            },
            {
                "type": "callout",
                "title": "与 Qwen2.5-Omni（TMRoPE）的关键差异",
                "text": (
                    "不同于 Qwen2.5-Omni 在 TMRoPE 中让音视频共享对齐的物理时间轴 <code>T</code> 坐标，"
                    "WeMM-Video <b>不在 RoPE 层面让音频与视觉在 <code>T</code> 轴重叠</b>，而是通过“时间片交错的局部紧邻排列 + 每片开头的显式文本时间戳 <code>&lt;t seconds&gt;</code>”"
                    "实现音画时间同步。这种设计改动极小，能够无缝兼容 Qwen3.5 原生视觉位置编码与混合注意力主干。"
                ),
            },
            {
                "type": "subsection",
                "title": "6.3 Qwen3.5 混合线性注意力与显存随视频时长的关系",
            },
            {
                "type": "bullets",
                "items": [
                    "<b>3:1 混合注意力结构（极省 KV Cache）：</b>以 <code>WeMM-Video-4B</code>（<code>config.json</code>）为例，32 层主干中 <b>24 层为 <code>linear_attention</code></b>（固定状态显存，不随序列长度增长），仅 <b>8 层为 <code>full_attention</code></b>（GQA：4 KV heads, <code>head_dim=256</code>）。因此每 token 的 KV Cache 仅约 <b>32 KB</b>，即便 10,000 tokens 也仅占 ~320 MB。",
                    "<b>随视频时长增长的真正显存大头：</b>（1）<b>Whisper 音频编码器激活显存</b>——音频按 30 秒切片送入 32 层 Whisper Encoder，7 分钟（15 段）BF16 推理时音频编码峰值多占约 4–6 GiB；（2）<b>LLM Prefill 临时激活</b>——随总输入 token（主要由 <code>10 × 时长(秒)</code> 的音频 token 驱动）线性增长；（3）<b>视觉 ViT 激活</b>——仅取决于 <code>total_pixels</code> 与 <code>max_frames</code>，有明确上限。",
                ],
            },
            {
                "type": "subsection",
                "title": "6.4 硬件显存与推理速度对比（T4 vs L4 vs RTX 3090）",
            },
            {
                "type": "table",
                "headers": ["GPU 型号", "显存 / 带宽 / BF16", "4B 可运行精度", "7 分钟音视频估算速度（4B）", "适用场景"],
                "rows": [
                    [
                        "Colab T4",
                        "14.56 GiB / 320 GB/s\n无原生 BF16",
                        "4-bit NF4（3.59 GiB）\nBF16 在音频编码 OOM",
                        "Prefill ~18s；Decode ~6 tok/s\n（实测，未装 FLA 慢路径）",
                        "低成本验证（~1.24 CU/hr）",
                    ],
                    [
                        "Colab L4",
                        "24 GiB / 300 GB/s\n原生 BF16",
                        "原版 BF16（10.45 GiB）",
                        "Prefill ~8–12s；Decode ~18–25 tok/s",
                        "省 CU 跑无损 BF16 调研",
                    ],
                    [
                        "RTX 3090",
                        "24 GiB / 936 GB/s\n原生 BF16 Tensor Core",
                        "4B 原版 BF16（余 13.5 GiB）\n9B 4-bit / AWQ（7–10 GiB）",
                        "Prefill ~3–6s；\nTransformers+FLA ~45–70 tok/s；\npatched vLLM ~70–90+ tok/s",
                        "本地主力推理（比 T4 快 8–15×）",
                    ],
                ],
                "col_widths": [0.13, 0.21, 0.21, 0.27, 0.18],
            },
        ],
    },
    # -------------------------------------------------------------------------
    # 第 7 章：WeMM-Video-4B 实测记录与工程部署指南
    # -------------------------------------------------------------------------
    {
        "title": "7. WeMM-Video-4B 实测记录与工程部署指南",
        "blocks": [
            {
                "type": "subsection",
                "title": "7.1 Colab T4 实测基准（7 分 11 秒中文音视频）",
            },
            {
                "type": "paragraph",
                "text": (
                    "测试素材：<code>5亿年祖传Bug，“脊柱裂”为何在人类身上发生？.mp4</code>（430.81 秒，1920×1080 AV1 + 48 kHz AAC，40.4 MB），"
                    "输入配置 <code>video_audio</code>（<code>max_frames=32, total_pixels=262,144</code>），在 Colab T4（1.24 CU/hr）上端到端实测总计仅消耗 <b>0.41 CU</b>。"
                ),
            },
            {
                "type": "table",
                "headers": ["测试配置", "模型常驻 / 峰值显存", "输入 → 输出 Tokens", "总耗时（生成耗时）", "实测表现"],
                "rows": [
                    ["4B BF16 原版", "10.45 GiB / OOM", "—", "—", "Whisper 音频编码需 ~3.5+ GiB，超出 T4 14.56 GiB 上限"],
                    ["4B 4-bit NF4\n(Instruct 总结)", "3.59 GiB / 10.05 GiB", "4,932 → 808", "152.5s (134.6s)", "完整还原科普逻辑、口语梗、生物术语与结尾升华"],
                    ["4B 4-bit NF4\n(Thinking 推理)", "3.59 GiB / 10.05 GiB", "4,939 → 1,536（截断）", "233.6s (215.0s)", "&lt;think&gt; 占 ~1200 tokens 导致正文截断；偶发“脊索→棘索”"],
                ],
                "col_widths": [0.18, 0.20, 0.17, 0.16, 0.29],
            },
            {
                "type": "subsection",
                "title": "7.2 工程部署踩坑与优化建议",
            },
            {
                "type": "bullets",
                "items": [
                    "<b>必须锁定 <code>transformers==5.2.0</code>：</b>新版 <code>transformers</code>（5.20+）移除了 <code>invert_attention_mask</code>，会导致自定义模块 <code>h5_modeling_bert.py</code> 报 <code>AttributeError</code>；同时必须安装 <code>torchcodec</code> 与 <code>soundfile</code> 供音视频解码。",
                    "<b>计算精度必须使用 <code>bfloat16</code>：</b>音频分支 <code>h5_modeling_whisper.py</code> 内部 Q-Former 固定使用 BF16，若在 T4 上强制传 <code>torch.float16</code> 会报 <code>expected scalar type Half but found BFloat16</code>。",
                    "<b>线性注意力加速依赖：</b>生产/本地 3090 部署时建议安装 <code>flash-linear-attention</code> 与 <code>causal-conv1d</code>（或使用官方 patched vLLM），避免 24 层线性注意力退化为纯 PyTorch 慢路径。",
                    "<b>Thinking 模式输出预算：</b>Thinking 链条本身通常消耗 1,000+ tokens，建议设置 <code>max_new_tokens &gt;= 2048</code>；若需精确定位长视频时间戳，应适当提高 <code>max_frames</code>（如 64–128），避免低抽帧导致模型估算时间戳压缩。",
                    "<b>模型存储与缓存策略（2B / 4B / 9B）：</b>在 Colab 上调研时，<b>推荐直接从 Hugging Face 开启 <code>hf_transfer</code> 现拉 + 同会话复用本地 SSD</b>（实测 4B 10.5 GB 仅需 ~30 秒，优于 Google Drive FUSE 读取且不占云盘配额）；迁移到本地 3090 时再下载至本地 SSD（<code>HF_HOME</code>）永久离线缓存。",
                ],
            },
        ],
    },
    # -------------------------------------------------------------------------
    # 第 8 章：后续扩展预留章节（按模型结构继续补充）
    # -------------------------------------------------------------------------
    {
        "title": "8. 后续待补充章节（按模型结构预留）",
        "blocks": [
            {
                "type": "bullets",
                "items": [
                    "<b>视觉编码器内部细节：</b>Qwen3.5 / Qwen3.6 Vision Encoder 内部结构与 2D/3D Patch Embedding 实现细节。",
                    "<b>训练与后训练配方：</b>1.2T 渐进式预训练三阶段，以及 Multi-Teacher OPD、Anti-Repetition MrDPO 与 Specialist RL。",
                    "<b>多规格横向对比实测：</b>高分辨率视觉参数（如 <code>total_pixels=4M~25M</code>）下的字幕/图表 OCR 效果，以及 <code>WeMM-Video-9B</code> 与 <code>4B</code> 的精度/显存对比。",
                ],
            },
        ],
    },
]


# =============================================================================
# 第二部分：PDF 排版与渲染引擎（通常无需修改）
# =============================================================================

PALETTE = {
    "primary": colors.HexColor("#1B365D"),      # 深蓝主色
    "accent": colors.HexColor("#2B6CB0"),       # 强调蓝
    "text": colors.HexColor("#1F2937"),         # 正文深灰
    "muted": colors.HexColor("#6B7280"),        # 次要说明灰
    "border": colors.HexColor("#D1D5DB"),       # 表格与分割线灰
    "table_header_bg": colors.HexColor("#1B365D"),
    "table_alt_bg": colors.HexColor("#F3F6FA"),
    "code_bg": colors.HexColor("#F4F6F8"),
    "callout_bg": colors.HexColor("#EDF4FC"),
    "callout_border": colors.HexColor("#2B6CB0"),
}


def register_chinese_font() -> tuple[str, str]:
    """
    自动查找并注册可用的中文字体。
    返回 (regular_font_name, bold_font_name)。
    """
    candidates = [
        # Linux (TrueType CJK)
        ("/usr/share/fonts/truetype/wqy/wqy-zenhei.ttc", 0),
        ("/usr/share/fonts/truetype/wqy/wqy-microhei.ttc", 0),
        ("/usr/share/fonts/truetype/arphic/uming.ttc", 0),
        ("/usr/share/fonts/truetype/droid/DroidSansFallbackFull.ttf", None),
        # macOS
        ("/System/Library/Fonts/STHeiti Light.ttc", 0),
        ("/System/Library/Fonts/PingFang.ttc", 0),
        ("/Library/Fonts/Arial Unicode.ttf", None),
        # Windows
        ("C:/Windows/Fonts/msyh.ttc", 0),
        ("C:/Windows/Fonts/simhei.ttf", None),
        ("C:/Windows/Fonts/simsun.ttc", 0),
    ]

    for font_path, subfont_index in candidates:
        path = Path(font_path)
        if not path.exists():
            continue
        try:
            kwargs = {"subfontIndex": subfont_index} if subfont_index is not None else {}
            pdfmetrics.registerFont(TTFont("CJKRegular", str(path), **kwargs))
            # TrueType 单字重字体复用同一字体名，标题通过字号与颜色区分层级
            return "CJKRegular", "CJKRegular"
        except Exception:
            continue

    # 通用兜底：ReportLab 内置中文 CID 字体（无需本地字体文件）
    pdfmetrics.registerFont(UnicodeCIDFont("STSong-Light"))
    return "STSong-Light", "STSong-Light"


def build_styles(font_regular: str, font_bold: str) -> dict[str, ParagraphStyle]:
    base = getSampleStyleSheet()
    return {
        "doc_title": ParagraphStyle(
            "DocTitle",
            parent=base["Title"],
            fontName=font_bold,
            fontSize=22,
            leading=30,
            textColor=PALETTE["primary"],
            alignment=TA_LEFT,
            spaceAfter=4,
        ),
        "doc_subtitle": ParagraphStyle(
            "DocSubtitle",
            parent=base["Normal"],
            fontName=font_regular,
            fontSize=11,
            leading=16,
            textColor=PALETTE["accent"],
            spaceAfter=8,
        ),
        "doc_meta": ParagraphStyle(
            "DocMeta",
            parent=base["Normal"],
            fontName=font_regular,
            fontSize=8.5,
            leading=13,
            textColor=PALETTE["muted"],
            spaceAfter=2,
        ),
        "h1": ParagraphStyle(
            "H1",
            parent=base["Heading1"],
            fontName=font_bold,
            fontSize=14.5,
            leading=21,
            textColor=PALETTE["primary"],
            spaceBefore=14,
            spaceAfter=6,
            keepWithNext=True,
        ),
        "h2": ParagraphStyle(
            "H2",
            parent=base["Heading2"],
            fontName=font_bold,
            fontSize=11.5,
            leading=17,
            textColor=PALETTE["accent"],
            spaceBefore=9,
            spaceAfter=4,
            keepWithNext=True,
        ),
        "body": ParagraphStyle(
            "Body",
            parent=base["Normal"],
            fontName=font_regular,
            fontSize=9.8,
            leading=16,
            textColor=PALETTE["text"],
            alignment=TA_JUSTIFY,
            spaceAfter=6,
            wordWrap="CJK",
        ),
        "bullet": ParagraphStyle(
            "BulletItem",
            parent=base["Normal"],
            fontName=font_regular,
            fontSize=9.6,
            leading=15.5,
            textColor=PALETTE["text"],
            alignment=TA_LEFT,
            spaceAfter=3,
            wordWrap="CJK",
        ),
        "table_header": ParagraphStyle(
            "TableHeader",
            parent=base["Normal"],
            fontName=font_bold,
            fontSize=9.0,
            leading=13,
            textColor=colors.white,
            alignment=TA_LEFT,
            wordWrap="CJK",
        ),
        "table_cell": ParagraphStyle(
            "TableCell",
            parent=base["Normal"],
            fontName=font_regular,
            fontSize=8.8,
            leading=13,
            textColor=PALETTE["text"],
            alignment=TA_LEFT,
            wordWrap="CJK",
        ),
        "code_title": ParagraphStyle(
            "CodeTitle",
            parent=base["Normal"],
            fontName=font_bold,
            fontSize=8.8,
            leading=12,
            textColor=PALETTE["primary"],
            spaceBefore=2,
            spaceAfter=2,
        ),
        "code": ParagraphStyle(
            "CodeBlock",
            parent=base["Code"],
            fontName=font_regular,
            fontSize=8.3,
            leading=13,
            textColor=colors.HexColor("#111827"),
            leftIndent=0,
            rightIndent=0,
        ),
        "callout_title": ParagraphStyle(
            "CalloutTitle",
            parent=base["Normal"],
            fontName=font_bold,
            fontSize=9.5,
            leading=14,
            textColor=PALETTE["primary"],
            spaceAfter=2,
            wordWrap="CJK",
        ),
        "callout_body": ParagraphStyle(
            "CalloutBody",
            parent=base["Normal"],
            fontName=font_regular,
            fontSize=9.3,
            leading=14.8,
            textColor=PALETTE["text"],
            wordWrap="CJK",
        ),
    }


def format_inline_markup(text: str) -> str:
    """将 <code>...</code> 转换为 ReportLab 支持的浅色高亮样式。"""
    return (
        text.replace("<code>", '<font color="#1E40AF">')
        .replace("</code>", "</font>")
        .replace("\n", "<br/>")
    )


def render_table(block: dict[str, Any], styles: dict[str, ParagraphStyle], content_width: float) -> Table:
    headers = [Paragraph(format_inline_markup(h), styles["table_header"]) for h in block["headers"]]
    rows = [
        [Paragraph(format_inline_markup(str(cell)), styles["table_cell"]) for cell in row]
        for row in block["rows"]
    ]
    data = [headers, *rows]

    ratios = block.get("col_widths")
    if ratios and len(ratios) == len(headers):
        col_widths = [content_width * r for r in ratios]
    else:
        col_widths = [content_width / len(headers)] * len(headers)

    table = Table(data, colWidths=col_widths, repeatRows=1)
    style_cmds = [
        ("BACKGROUND", (0, 0), (-1, 0), PALETTE["table_header_bg"]),
        ("VALIGN", (0, 0), (-1, -1), "TOP"),
        ("LEFTPADDING", (0, 0), (-1, -1), 6),
        ("RIGHTPADDING", (0, 0), (-1, -1), 6),
        ("TOPPADDING", (0, 0), (-1, -1), 5),
        ("BOTTOMPADDING", (0, 0), (-1, -1), 5),
        ("GRID", (0, 0), (-1, -1), 0.4, PALETTE["border"]),
        ("LINEBELOW", (0, 0), (-1, 0), 1.0, PALETTE["primary"]),
    ]
    for r_idx in range(1, len(data)):
        if r_idx % 2 == 0:
            style_cmds.append(("BACKGROUND", (0, r_idx), (-1, r_idx), PALETTE["table_alt_bg"]))
    table.setStyle(TableStyle(style_cmds))
    return table


def render_code_block(block: dict[str, Any], styles: dict[str, ParagraphStyle], content_width: float):
    inner = []
    if block.get("title"):
        inner.append(Paragraph(block["title"], styles["code_title"]))
    inner.append(Preformatted(block["text"], styles["code"]))

    box = Table([[inner]], colWidths=[content_width])
    box.setStyle(
        TableStyle(
            [
                ("BACKGROUND", (0, 0), (-1, -1), PALETTE["code_bg"]),
                ("BOX", (0, 0), (-1, -1), 0.5, PALETTE["border"]),
                ("LINEBEFORE", (0, 0), (0, -1), 2.5, PALETTE["primary"]),
                ("LEFTPADDING", (0, 0), (-1, -1), 9),
                ("RIGHTPADDING", (0, 0), (-1, -1), 8),
                ("TOPPADDING", (0, 0), (-1, -1), 6),
                ("BOTTOMPADDING", (0, 0), (-1, -1), 6),
            ]
        )
    )
    return KeepTogether([box])


def render_callout(block: dict[str, Any], styles: dict[str, ParagraphStyle], content_width: float):
    inner = [
        Paragraph(format_inline_markup(block["title"]), styles["callout_title"]),
        Paragraph(format_inline_markup(block["text"]), styles["callout_body"]),
    ]
    box = Table([[inner]], colWidths=[content_width])
    box.setStyle(
        TableStyle(
            [
                ("BACKGROUND", (0, 0), (-1, -1), PALETTE["callout_bg"]),
                ("BOX", (0, 0), (-1, -1), 0.4, PALETTE["border"]),
                ("LINEBEFORE", (0, 0), (0, -1), 3.0, PALETTE["callout_border"]),
                ("LEFTPADDING", (0, 0), (-1, -1), 10),
                ("RIGHTPADDING", (0, 0), (-1, -1), 9),
                ("TOPPADDING", (0, 0), (-1, -1), 6),
                ("BOTTOMPADDING", (0, 0), (-1, -1), 6),
            ]
        )
    )
    return KeepTogether([box])


def make_page_decorator(font_regular: str):
    def draw_header_footer(canvas, doc):
        canvas.saveState()
        page_w, page_h = A4

        # 页眉（首页不绘制页眉，保持封面感）
        if doc.page > 1:
            canvas.setStrokeColor(PALETTE["border"])
            canvas.setLineWidth(0.5)
            canvas.line(doc.leftMargin, page_h - 14 * mm, page_w - doc.rightMargin, page_h - 14 * mm)
            canvas.setFont(font_regular, 8)
            canvas.setFillColor(PALETTE["muted"])
            canvas.drawString(doc.leftMargin, page_h - 12 * mm, DOC_META["header_text"])

        # 页脚与页码
        canvas.setStrokeColor(PALETTE["border"])
        canvas.setLineWidth(0.5)
        canvas.line(doc.leftMargin, 14 * mm, page_w - doc.rightMargin, 14 * mm)
        canvas.setFont(font_regular, 8)
        canvas.setFillColor(PALETTE["muted"])
        canvas.drawString(doc.leftMargin, 9.5 * mm, DOC_META["footer_left"])
        canvas.drawRightString(page_w - doc.rightMargin, 9.5 * mm, f"Page {doc.page}")

        canvas.restoreState()

    return draw_header_footer


def generate_pdf(output_path: Path) -> Path:
    font_regular, font_bold = register_chinese_font()
    styles = build_styles(font_regular, font_bold)

    doc = SimpleDocTemplate(
        str(output_path),
        pagesize=A4,
        leftMargin=18 * mm,
        rightMargin=18 * mm,
        topMargin=20 * mm,
        bottomMargin=20 * mm,
        title=DOC_META["title"],
        author="WeMM-Video Technical Notes",
    )
    content_width = A4[0] - doc.leftMargin - doc.rightMargin

    story = []

    # 顶部标题区
    story.append(Paragraph(DOC_META["title"], styles["doc_title"]))
    story.append(Paragraph(DOC_META["subtitle"], styles["doc_subtitle"]))
    for line in DOC_META["meta_lines"]:
        story.append(Paragraph(line, styles["doc_meta"]))
    story.append(Spacer(1, 3 * mm))
    story.append(HRFlowable(width="100%", thickness=1.2, color=PALETTE["primary"], spaceAfter=6))

    # 逐章渲染
    for chapter in CHAPTERS:
        story.append(Paragraph(chapter["title"], styles["h1"]))
        story.append(HRFlowable(width="100%", thickness=0.5, color=PALETTE["border"], spaceAfter=6))

        for block in chapter["blocks"]:
            btype = block["type"]
            if btype == "subsection":
                story.append(Paragraph(block["title"], styles["h2"]))
            elif btype == "paragraph":
                story.append(Paragraph(format_inline_markup(block["text"]), styles["body"]))
            elif btype == "bullets":
                items = [
                    ListItem(
                        Paragraph(format_inline_markup(item), styles["bullet"]),
                        leftIndent=12,
                        bulletColor=PALETTE["accent"],
                    )
                    for item in block["items"]
                ]
                story.append(ListFlowable(items, bulletType="bullet", start="•", leftIndent=12, spaceAfter=5))
            elif btype == "table":
                tbl = render_table(block, styles, content_width)
                if len(block["rows"]) <= 8:
                    story.append(KeepTogether([Spacer(1, 1.5 * mm), tbl, Spacer(1, 4 * mm)]))
                else:
                    story.append(Spacer(1, 1.5 * mm))
                    story.append(tbl)
                    story.append(Spacer(1, 4 * mm))
            elif btype == "code":
                story.append(Spacer(1, 1.5 * mm))
                story.append(render_code_block(block, styles, content_width))
                story.append(Spacer(1, 4 * mm))
            elif btype == "callout":
                story.append(Spacer(1, 1.5 * mm))
                story.append(render_callout(block, styles, content_width))
                story.append(Spacer(1, 4 * mm))
            else:
                raise ValueError(f"Unsupported block type: {btype}")

    decorator = make_page_decorator(font_regular)
    doc.build(story, onFirstPage=decorator, onLaterPages=decorator)
    return output_path


def main() -> None:
    parser = argparse.ArgumentParser(description="生成 WeMM-Video 技术解析 PDF 文档")
    parser.add_argument(
        "-o",
        "--output",
        type=Path,
        default=Path(__file__).resolve().parent / "WeMM-Video_Technical_Notes.pdf",
        help="输出 PDF 文件路径（默认：同目录下的 WeMM-Video_Technical_Notes.pdf）",
    )
    args = parser.parse_args()
    out = generate_pdf(args.output)
    print(f"PDF generated successfully: {out}")


if __name__ == "__main__":
    main()
