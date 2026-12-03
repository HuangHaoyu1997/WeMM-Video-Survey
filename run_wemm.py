#!/usr/bin/env python3
"""WeMM-Video-4B-GGUF 本地推理与耗时分析脚本"""

import argparse
import json
import os
import shutil
import subprocess
import sys
import time
from datetime import datetime
from pathlib import Path

# ========= 默认配置（可按需修改） =========
DEFAULT_MODEL_DIR = os.environ.get(
    "MODEL_DIR",
    "/mnt/d/LLM_models/多模态大模型/WeMM-Video-9B-GGUF",
)
DEFAULT_WEMM_BIN = (
    shutil.which("wemm-native")
    or str(Path(__file__).resolve().parent / "native/install-cuda/bin/wemm-native")
)
DEFAULT_SYSTEM = "你是一个专业的视频内容理解专家。"

# DEFAULT_PROMPT = '''请用中文提炼这段视频的核心内容摘要，遵循“高信息密度、去水留干”原则：

# 1. **一句话总览**：概括视频核心主题、主要人物（含身份）及性质（如访谈、教程、品牌对谈等）。
# 2. **核心议题分段**（按话题/逻辑转折分段，标注对应时间范围）：
#    - 直接提炼每个阶段的核心观点、关键论据和代表性金句。
#    - 跳过片头空镜、人物入座、客套寒暄和重复铺垫，不要为无实质内容的片段单独分段。
#    - **画面取舍原则**：忽略纯装饰性场景（如布景、沙发、普通镜头切换），仅在画面出现重要信息增量时补充（如屏幕字幕/数据、PPT、关键操作步骤、人物头衔或品牌/产品露出）。
# 3. **结论与要点**：用 3 条以内总结全片最值得记住的结论。

# 注意：结合语境与屏幕字幕修正语音同音错别字，不要自行脑补视频未提及的典故出处。
# '''

DEFAULT_PROMPT_old = '''请用中文提炼这段视频的高信息密度内容摘要，严格按照以下结构输出：

## 全文摘要
用 3-6 句话概括全片核心主题、主要人物（含身份）、视频性质及核心结论。

## 分段摘要
（按话题或逻辑转折划分若干段落，段落数量根据视频长度和内容密度合理取舍）

### MM:SS - MM:SS 分段标题
- **5-15字核心短语**：对该要点的详细解释语句。
- **5-15字核心短语**：对该要点的详细解释语句。
- ...

### MM:SS - MM:SS 分段标题
- **5-15字核心短语**：对该要点的详细解释语句。
- **5-15字核心短语**：对该要点的详细解释语句。
- ...

...

格式与取舍要求：
1. **结构规范**：只输出「全文摘要」和「分段摘要」两部分，不要额外增加其他章节。每个分段包含 2-5 个要点（根据该段信息量动态取舍，不硬凑）；每个要点必须遵循「**5-15字短语**：解释语句」的格式。
2. **去水留干**：跳过片头空镜、人物入座、客套寒暄和重复铺垫，不要为无实质内容的片段单独分段。
3. **画面取舍**：忽略纯装饰性场景（如布景、沙发、普通镜头切换），仅在画面带来实质信息增量时融入要点中（如屏幕字幕/数据、PPT、关键操作、人物头衔或品牌露出）。
4. **准确性**：结合语境与屏幕字幕修正语音同音错别字；听不清处用转述概括代替直接引用，不要硬拼同音字，也不要自行脑补视频未提及的典故出处。'''

DEFAULT_PROMPT = '''请用中文为这段视频整理一份**详尽、高还原度的结构化内容笔记**，严格按照以下结构输出：

## 全文摘要
用 4-8 句话完整概括全片核心主题、主要人物（含身份）、视频性质、核心论证脉络及最终结论。

## 分段笔记
（按话题或子论点推进细化分段，信息密集处每 1-2 分钟即可单独分段，避免把三四分钟的内容合并为一段）

### MM:SS - MM:SS 分段标题
- **5-15字核心短语**：（2-4 句话，约 60-150 字的详尽阐述。写清该要点的具体原理/观点、视频中举的具体例子/数字/工具/对比，以及背后的因果逻辑或实操结论。）
- ...

写作与详尽度要求：
1. **结构规范**：只输出「全文摘要」和「分段笔记」两部分。每个分段包含 **3-6 个要点**；每个要点必须遵循「**5-15字短语**：详尽阐述」的格式。
2. **充分展开，禁止一笔带过**：每条要点的阐述部分必须写足 **2-4 句话**，尽量保留视频中的**具体案例、数字、专有名词、步骤细节、人物对比观点及关键原话**，不要把内容过度浓缩成一句话提纲。
   - ❌ 过简示例：`**分块导致的语义断裂**：机械分块可能截断关键语义，导致检索结果偏差。`
   - ✅ 合格示例：`**机械分块导致语义与指代断裂**：在按固定字数或段落切分长文档时，上下文很容易在关键位置被硬生生切断。例如视频中提到“我是海文”这句话如果被拆到两个不同片段里，后半段中的“我”就会失去明确指代，后续检索时模型拿到的只是残缺上下文，进而导致理解偏差或答非所问。`
3. **保留思考中的细节**：如果你在分析过程中梳理出了具体的案例、数据、画面字幕或推理过程，请**完整写入最终正文**，不要在最终输出时做二次精简。
4. **内容取舍与准确性**：仅跳过纯片头空镜、客套寒暄和纯装饰性布景；画面中出现重要信息增量（字幕、数据、PPT、图表、代码、操作步骤、品牌/工具名）时要融入阐述中。结合语境修正语音同音错别字，听不清处用转述概括，不要自行脑补视频未提及的典故。
'''
# =========================================


def parse_args():
    p = argparse.ArgumentParser(description="运行 WeMM-Video GGUF 并记录各阶段耗时")
    p.add_argument("video", help="视频路径（WSL 路径，如 /mnt/d/videos/demo.mp4）")
    p.add_argument("-p", "--prompt", default=DEFAULT_PROMPT, help="提问内容")
    p.add_argument("--system", default=DEFAULT_SYSTEM, help="System prompt")
    p.add_argument("--thinking", action=argparse.BooleanOptionalAction, default=True, help="开启模型 Thinking 思考模式")
    p.add_argument("--model-dir", default=DEFAULT_MODEL_DIR, help="GGUF 模型目录")
    p.add_argument("--bin", dest="wemm_bin", default=DEFAULT_WEMM_BIN, help="wemm-native 路径")
    p.add_argument("--no-audio", action="store_true", help="仅看画面，不处理音轨")
    p.add_argument("--gpu-layers", type=int, default=99)
    p.add_argument("--audio-compute", default="bf16", choices=["bf16", "f32"])
    p.add_argument("--context", type=int, default=49152)
    p.add_argument("--fps", type=float, default=0.5)
    p.add_argument("--max-frames", type=int, default=96)
    p.add_argument("--total-pixels", type=int, default=25165824)
    p.add_argument(
        "--max-new-tokens",
        type=int,
        default=None,
        help="最大生成 token 数（默认：普通模式 1024，--thinking 模式 4096）",
    )
    p.add_argument("--threads", type=int, default=8)
    p.add_argument("--out-dir", default="outputs", help="输出 json 和 log 的目录")
    p.add_argument("--quiet", action="store_true", help="终端不刷屏详细日志（仍写入 log 文件）")
    return p.parse_args()


def build_thinking_request(args, max_new_tokens: int) -> dict:
    """构造 WeMM-Video Thinking 模式的 request.json（对应 enable_thinking=True）。"""
    video_abs = str(Path(args.video).resolve())
    formatted_prompt = (
        f"<|im_start|>system\n{args.system}<|im_end|>\n"
        f"<|im_start|>user\n<__media__>\n{args.prompt}<|im_end|>\n"
        f"<|im_start|>assistant\n<think>\n"
    )
    req = {
        "prompt": formatted_prompt,
        "media": [video_abs],
        "max_new_tokens": max_new_tokens,
        "fps": args.fps,
        "save_embeddings": False,
        "raw_video": video_abs,
        "max_frames": args.max_frames,
        "total_pixels": args.total_pixels,
    }
    if not args.no_audio:
        req["raw_audio"] = [video_abs]
        req["use_audio_in_video"] = True
        req["timestamp_interval_sec"] = float(os.environ.get("TIMESTAMP_INTERVAL_SEC", "1.0"))
    return req


def main():
    args = parse_args()
    model_dir = Path(args.model_dir)
    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    max_new_tokens = (
        args.max_new_tokens
        if args.max_new_tokens is not None
        else (8192 if args.thinking else 2048)
    )

    tag = datetime.now().strftime("%Y%m%d_%H%M%S")
    video_stem = Path(args.video).stem[:30]
    json_path = out_dir / f"{video_stem}_{tag}.json"
    log_path = out_dir / f"{video_stem}_{tag}.log"

    cmd = [
        "stdbuf", "-oL", "-eL",
        args.wemm_bin,
        "--model", str(model_dir / "language.gguf"),
        "--mmproj", str(model_dir / "mmproj.gguf"),
        "--gpu-layers", str(args.gpu_layers),
        "--context", str(args.context),
        "--max-new-tokens", str(max_new_tokens),
        "--threads", str(args.threads),
        "--output", str(json_path),
    ]

    if args.thinking:
        req_path = out_dir / f"{video_stem}_{tag}.request.json"
        req_data = build_thinking_request(args, max_new_tokens)
        req_path.write_text(json.dumps(req_data, ensure_ascii=False, indent=2), encoding="utf-8")
        cmd += ["--request", str(req_path)]
        if not args.no_audio:
            cmd += [
                "--audio-proj", str(model_dir / "audio.gguf"),
                "--audio-compute", args.audio_compute,
            ]
    else:
        cmd += [
            "--system", args.system,
            "--prompt", args.prompt,
            "--fps", str(args.fps),
            "--max-frames", str(args.max_frames),
            "--total-pixels", str(args.total_pixels),
        ]
        if args.no_audio:
            cmd += ["--video", args.video]
        else:
            cmd += [
                "--audio-proj", str(model_dir / "audio.gguf"),
                "--video-audio", args.video,
                "--audio-compute", args.audio_compute,
            ]

    mode_str = "Thinking" if args.thinking else "Instruct"
    print(f"▶ 开始推理: {args.video}  [模式: {mode_str}, max_new_tokens: {max_new_tokens}]")
    print(f"  日志路径: {log_path}")
    print(f"  结果路径: {json_path}\n")

    # 记录关键阶段时间点
    marks = {}
    t0 = prev = time.perf_counter()

    with open(log_path, "w", encoding="utf-8") as log_f:
        proc = subprocess.Popen(
            cmd,
            stdout=subprocess.PIPE,
            stderr=subprocess.STDOUT,
            text=True,
            encoding="utf-8",
            errors="replace",
            bufsize=1,
        )
        assert proc.stdout is not None
        for line in proc.stdout:
            now = time.perf_counter()
            elapsed = now - t0
            delta = now - prev
            prev = now

            stamped = f"[{elapsed:7.2f}s | +{delta:6.2f}s] {line}"
            log_f.write(stamped)
            log_f.flush()
            if not args.quiet:
                sys.stdout.write(stamped)
                sys.stdout.flush()

            # 捕获阶段节点
            if "cuda_init" not in marks and "ggml_cuda_init:" in line:
                marks["cuda_init"] = elapsed
            elif "lang_loaded" not in marks and "load_tensors: offloaded" in line:
                marks["lang_loaded"] = elapsed
            elif "mmproj_loaded" not in marks and "mmproj.gguf" in line and "load_tensors: loaded" in line:
                marks["mmproj_loaded"] = elapsed
            elif "clip_start" not in marks and "clip_encode:" in line:
                marks["clip_start"] = elapsed
            if "clip_encode:" in line:
                marks["clip_end"] = elapsed

        ret = proc.wait()

    total_time = time.perf_counter() - t0
    if ret != 0:
        print(f"\n❌ 运行失败（退出码 {ret}），请检查日志: {log_path}")
        sys.exit(ret)

    # 读取 JSON 输出并打印汇总
    data = json.loads(json_path.read_text(encoding="utf-8"))
    out_tokens = len(data.get("token_ids", []))
    prefill_s = data.get("prefill_seconds", 0.0)
    infer_s = data.get("seconds", 0.0)
    decode_s = max(infer_s - prefill_s, 1e-6)
    tps = out_tokens / decode_s if out_tokens else 0.0
    raw_text = data.get("text", "").strip()

    if args.thinking:
        if "</think>" in raw_text:
            thought, answer = raw_text.split("</think>", 1)
            print("\n" + "=" * 60)
            print("【思考过程 (Thinking)】")
            print("=" * 60)
            print(thought.strip())
            print("\n" + "=" * 60)
            print("【模型回答】")
            print("=" * 60)
            print(answer.strip())
        else:
            print("\n" + "=" * 60)
            print("【思考过程未结束（已达 max-new-tokens 上限，建议调大 --max-new-tokens）】")
            print("=" * 60)
            print(raw_text)
    else:
        print("\n" + "=" * 60)
        print("【模型回答】")
        print("=" * 60)
        print(raw_text)

    print("\n" + "=" * 60)
    print("【各阶段耗时汇总】")
    print("=" * 60)
    t_cuda = marks.get("cuda_init", 0.0)
    t_lang = marks.get("lang_loaded", t_cuda)
    t_mm = marks.get("mmproj_loaded", t_lang)
    t_c0 = marks.get("clip_start", t_mm)
    t_c1 = marks.get("clip_end", t_c0)

    media_prep_s = t_cuda
    lang_load_s = max(t_lang - t_cuda, 0.0)
    mmproj_load_s = max(t_mm - t_lang, 0.0)
    vis_prefill_s = max(t_c1 - t_c0, 0.0)

    # wemm-native 未单独打印 audio.gguf 加载结束日志，按同盘 I/O 速率与文件大小比例拆出估算值
    audio_load_s = 0.0
    audio_encode_s = 0.0
    if not args.no_audio:
        audio_stage_s = max(t_c0 - t_mm, 0.0)
        lang_file = model_dir / "language.gguf"
        audio_file = model_dir / "audio.gguf"
        if lang_file.exists() and audio_file.exists() and lang_file.stat().st_size > 0:
            ratio = audio_file.stat().st_size / lang_file.stat().st_size
            audio_load_s = min(audio_stage_s, lang_load_s * ratio)
        audio_encode_s = max(audio_stage_s - audio_load_s, 0.0)

    load_total_s = lang_load_s + mmproj_load_s + audio_load_s
    gpu_infer_s = audio_encode_s + vis_prefill_s + decode_s
    infer_total_s = media_prep_s + gpu_infer_s

    print("  [一、模型加载（服务常驻后仅加载一次）]")
    print(f"    - 加载 language.gguf       : {lang_load_s:6.2f}s")
    print(f"    - 加载 mmproj + 初始化      : {mmproj_load_s:6.2f}s")
    if not args.no_audio:
        print(f"    - 加载 audio.gguf (估算)   : {audio_load_s:6.2f}s")
    print(f"    => 模型加载小计            : {load_total_s:6.2f}s")

    print("\n  [二、单次推理（每次视频请求耗时）]")
    print(f"    - 音视频解码与预处理 (CPU) : {media_prep_s:6.2f}s")
    if not args.no_audio:
        print(f"    - 音频编码 (GPU, 估算)     : {audio_encode_s:6.2f}s")
    print(f"    - 视觉编码 + Prefill (GPU) : {vis_prefill_s:6.2f}s")
    print(f"    - 文本生成 Decode (GPU)    : {decode_s:6.2f}s  ({out_tokens} tokens, {tps:.1f} tok/s)")
    print(f"    => 纯 GPU 推理小计         : {gpu_infer_s:6.2f}s")
    print(f"    => 单次推理总计 (含解码)   : {infer_total_s:6.2f}s")

    print("\n  ----------------------------------------")
    print(f"  端到端总耗时 (加载+推理)     : {total_time:6.2f}s  (输入 {data.get('input_tokens')} tokens)")
    print(f"  日志: {log_path}")
    print(f"  结果: {json_path}")


if __name__ == "__main__":
    main()
