# video-SALMONN 系列与 WeMM-Video 数据集及 Benchmark 全景整理（含开源状态标注）

> [!NOTE]
> 本文档基于以下论文与技术报告的原始实验表格整理，并逐一核实了各 Benchmark 的开源/闭源及获取状态：
> - **video-SALMONN** ([arXiv:2406.15704](https://arxiv.org/abs/2406.15704), ICML 2024)
> - **video-SALMONN 2 / 2+** ([arXiv:2506.15220v3](https://arxiv.org/abs/2506.15220), Sep 2025)
> - **WeMM-Video** ([arXiv:2611.26409v1](https://arxiv.org/abs/2611.26409), Nov 2026，腾讯微信视觉 + 清华，一作同为 video-SALMONN 2 一作 Changli Tang，共评测 **123 个** Benchmark)
> - **同系扩展工作**（补充参考）：**video-SALMONN-o1** ([arXiv:2502.11775](https://arxiv.org/abs/2502.11775), ICML 2025 推理增强)、**video-SALMONN S** ([arXiv:2510.11129v2](https://arxiv.org/abs/2510.11129), ICML 2026 流式长记忆)、**video-SALMONN-R3** ([arXiv:2606.24477](https://arxiv.org/abs/2606.24477), Jun 2026 重看强化学习)。

### 开源状态图例
- **🟢 开源**：题目、标注与评测代码公开发布（Hugging Face / GitHub / Zenodo 等），可直接本地复现（部分视频需按脚本从 YouTube/公开源下载）。
- **🟡 受限开源 / 部分公开**：需申请审批（Gated / 科研许可）、仅公开 dev/mini 子集答案（主测试集需提交官方榜单），或仅附于论文补充材料/尚未完全释放全部测试文件。
- **🔴 闭源 / 未独立公开**：内部自建测试集、人工盲测评估，或未公开发布数据。

---

## 一、战略优先级总览：如果要发新模型打败它们，应该先打哪些榜？

### 核心必打榜（Tier 0 — 跨论文最高频重叠，发论文必须赢）

| Benchmark | 开源状态 | 考察核心能力 | 涉及论文 | 7B/9B 级标杆分数 | 35B/72B 级标杆分数 | 闭源参考 (Gemini-3.0-Flash) |
| :--- | :--- | :--- | :--- | :--- | :--- | :--- |
| **Video-MME (w/ audio)** | 🟢 开源 | 综合音视频理解（短/中/长） | 2/2+, o1, S, R3, WeMM | WeMM-9B: **85.1** (2+ 7B: 73.4, R3 8B: 76.3) | WeMM-35B-A3B: **86.4** (2+ 72B: 79.7) | 88.6 |
| **Daily-Omni** | 🟢 开源 | 日常真实场景音画协同 QA | 2/2+, R3, WeMM | WeMM-9B: **83.6** (R3 8B: 78.7, 2+ 7B: 71.8) | WeMM-35B-A3B: **83.4** (2+ 72B: 79.4) | 82.4 |
| **WorldSense** | 🟢 开源 | 真实世界全模态感知与推理 | 2/2+, WeMM | WeMM-9B: **63.4** (2+ 7B: 50.9) | WeMM-35B-A3B: **62.7** (2+ 72B: 56.5) | 63.8 |
| **AVUT (Human)** | 🟢 开源 (`tsinghua-ee/AVUTBenchmark`) | 音视频联合理解（去文本捷径） | 2/2+, R3, WeMM | WeMM-9B: **85.8** (R3 8B: 77.5, 2+ 7B: 69.5) | WeMM-35B-A3B: **85.9** (2+ 72B: 72.2) | 86.4 |
| **Video-Holmes** | 🟢 开源 | 复杂多步侦探式视频推理 | 2/2+, R3, WeMM | WeMM-9B: **61.3** (R3 8B: 54.6, 2+ 7B: 46.9) | WeMM-35B-A3B: **63.4** (2+ 72B: 57.8) | 71.2 |
| **OmniVideoBench** | 🟢 开源 (`NJU-LINK/OmniVideoBench`) | 细粒度跨模态音画对齐推理 | R3, WeMM | WeMM-9B: **52.8** (R3 8B: 43.9) | WeMM-35B-A3B: **55.3** | 63.3 |
| **LVOmniBench** | 🟢 开源 (`KD-TAO/LVOmniBench`) | 长视频全模态理解 | R3, WeMM | WeMM-9B: **51.0** (R3 8B: 42.9) | WeMM-35B-A3B: **52.6** | 59.8 |
| **RivaBench** | 🟢 开源 (`tsinghua-ee/RivaBench`) | 推理密集型 AVQA（脱口秀/学术/伪造检测） | o1, WeMM | WeMM-9B: **70.1** | WeMM-35B-A3B: **70.8** | 72.3 |
| **video-SALMONN 2 testset** | 🟢 开源 (`videoSALMONN2/video-SALMONN_2_testset`) | 音视频详细描述错误率（%Total ↓ 越低越好） | 2/2+, WeMM | 2 (7B): **22.9 ↓** (WeMM-9B: 30.9 ↓) | WeMM-35B-A3B: **27.5 ↓** (Instruct) | 37.7 ↓ |
| **MLVU (Dev) / LVBench** | 🟢 开源 | 无声长视频理解（防止加音频掉点） | 2/2+, S, WeMM | WeMM-9B: **82.4 / 68.2** (2+ 7B: 73.6 / 49.7) | WeMM-35B-A3B: **85.3 / 71.6** | 87.9 / 73.8 |

> [!TIP]
> **好消息**：Tier 0 的 **10 个核心必打榜全部为 🟢 开源**，可直接本地下载复现。
> **切入点洞察**：在 `Video-MME-v2 (w/ audio)`（54.9 vs Gemini 63.2）、`Video-Holmes`（63.4 vs 71.2）、`OmniVideoBench`（55.3 vs 63.3）、`MMOU (test-mini)`（74.5 vs 84.7）、`OmniReasoningBench`（45.4 vs 52.4）上，目前最强开源模型与闭源仍有 7–10 分的显著空间，最容易体现新模型的优越性。

---

## 二、各论文评测 Benchmark 完整清单与开源状态

### 1. video-SALMONN (ICML 2024, arXiv:2406.15704)

该论文提出 **SAVE (Speech-Audio-Visual Evaluation)** 基准（6 个单模态任务 + 4 个音视频任务，外加附录 Lip Reading 和 MUSIC-AVQA）。

| 类别 | 任务 | 测试数据集 | 开源状态 | 样本数 | 指标 | Zero-shot | video-SALMONN (13B) 成绩 |
| :--- | :--- | :--- | :--- | :--- | :--- | :--- | :--- |
| **单模态** | ASR | LibriSpeech test-clean | 🟢 开源 | 2,620 | WER ↓ | No | **2.6%** |
| **单模态** | AAC (音频描述) | AudioCaps test | 🟢 开源（音频需由 YouTube 下载） | 938 | SPIDEr ↑ | No | **49.7** |
| **单模态** | IC (图像描述) | Flickr30k test | 🟢 开源 | 1,000 | CIDEr ↑ | Yes | **89.6** |
| **单模态** | OCR | TextVQA test | 🟢 开源 | 1,000 | Acc ↑ | Yes | **37.8%** |
| **单模态** | VQA | GQA test-dev balanced | 🟢 开源 | 1,000 | Acc ↑ | Yes | **44.8%** |
| **单模态** | Video QA | NExT-QA test | 🟢 开源 | 1,000 | Acc ↑ | Yes | **49.6%** |
| **音视频** | AVSR | How2 dev5 | 🟢 开源（科研申请/公开镜像） | 500 | WER ↓ | No | **7.7%** |
| **音视频** | AVQA | Ego4D-QA + **Presentation-QA**（自建） | 🟡 Ego4D 需签协议；🔴 Presentation-QA 未独立开源 | 2,000 | Acc ↑ | Yes | **49.8% (E) / 70.5% (P)** |
| **音视频** | AVSSD (声源检测) | VGGSS | 🟢 开源 | 850 | Acc ↑ | Yes | **47.6%** (7B: 50.5%) |
| **音视频** | AVM (音画匹配) | SpokenCOCO + VGGSS | 🟢 开源 | 1,000 | Acc ↑ | Yes | **79.7%** |
| **附录补充** | Lip Reading / AVQA | LRS 等 Lip Reading / MUSIC-AVQA | 🟡 LRS 需学术申请 / 🟢 MUSIC-AVQA 开源 | — | — | — | 见 Appendix F / G |

---

### 2. video-SALMONN 2 / 2+ (Sep 2025, arXiv:2506.15220v3)

#### (1) 视频详细描述（Captioning）基准
| Benchmark | 开源状态 | 指标说明 | video-SALMONN 2 (7B) | GPT-4o (视觉) | Qwen2.5-Omni (7B) |
| :--- | :--- | :--- | :--- | :--- | :--- |
| **video-SALMONN 2 testset**（483 条人工标注） | 🟢 开源 (`videoSALMONN2/video-SALMONN_2_testset`) | %Miss ↓ / %Hall ↓ / %Total ↓（GPT-3.5 评测） | **10.0 / 12.9 / 22.9 ↓** | 17.0 / 14.2 / 31.2 ↓ | 26.7 / 21.7 / 48.1 ↓ |
| **VDC Detailed**（AuroraCap） | 🟢 开源 | %Acc ↑ \| Score ↑ | **46.1 \| 2.5** | 46.3 \| 2.5 | 39.7 \| 2.2 |
| **Video-MME (Caption-Based QA)** | 🟢 开源（基于 Video-MME + GPT-4o 评测） | 仅靠 Caption 做 QA 的准确率 ↑ | **65.9%** | 64.3% | 52.7% |
| **Human Elo Ranking** | 🔴 闭源（论文人工盲测） | 人工盲测 Elo 排名（Appendix H） | SOTA | — | — |

#### (2) 视频理解 QA 基准（5 个音视频 + 2 个无声长视频）
| 类别 | Benchmark | 开源状态 | 2+ (3B) | 2 (7B) | 2_F-16 (7B) | 2+ (7B) | 2+ (72B) |
| :--- | :--- | :--- | :--- | :--- | :--- | :--- | :--- |
| **音视频 QA** | **Video-MME** | 🟢 开源 | 68.3 | 67.4 | 70.2 | **73.4** | **79.7** |
| **音视频 QA** | **WorldSense** | 🟢 开源 | 48.3 | 48.6 | 49.6 | **50.9** | **56.5** |
| **音视频 QA** | **AVUT** | 🟢 开源 | 66.2 | 65.6 | 66.3 | **69.5** | **72.2** |
| **音视频 QA** | **Video-Holmes** | 🟢 开源 | 42.2 | 40.7 | 41.6 | **46.9** | **57.8** |
| **音视频 QA** | **DailyOmni** | 🟢 开源 | 67.7 | 66.3 | 66.8 | **71.8** | **79.4** |
| **无声长视频 QA** | **MLVU (Dev)** | 🟢 开源（Dev 子集公开） | 70.5 | 68.3 | 69.6 | **73.6** | **80.4** |
| **无声长视频 QA** | **LVBench** | 🟢 开源 | 48.6 | — | — | **49.7** | **55.5** |

---

### 3. video-SALMONN 同系扩展论文基准（o1 / S / R3）

| 论文 | 核心方向 | 评测 Benchmark 及开源状态 |
| :--- | :--- | :--- |
| **video-SALMONN-o1** (ICML 2025, 7B) | 音视频 CoT 推理 + pDPO | 🟢 `Video-MME` (65.6%)、🟢 `NExT-QA` (82.3%)、🟢 自建 **`RivaBench`**（`tsinghua-ee/RivaBench` / `BrianatCambridge/RivaBench`：StandUp 76.7%、Academic 48.3%、SynthDec F1 17.8%） |
| **video-SALMONN S** (ICML 2026, 8B) | 流式超长视频（>3小时）+ TTT 记忆 | 🟢 `Video-MME` (76.9%)、🟢 `LVBench` (55.6%)、🟢 `VideoEvalPro` (`TIGER-Lab/VideoEval-Pro`, 58.9%)、🟢 `StreamingBench` (67.1%)、🟡 自建 **`ELViM`**（46.7%，论文补充材料与 `bytedance/SALMONN` 的 `video-salmonn-S` 分支提供问题与代码，尚无独立一键 HF 数据包） |
| **video-SALMONN-R3** (Jun 2026, 8B) | 无 CoT 冷启动的重看 RL (DAPO) | 全部 🟢 开源：`Video-Holmes` (54.6)、`Daily-Omni` (78.7)、`AVUT` (77.5)、`OmniVideoBench` (43.9)、`Video-MME` (76.3)、`LVOmniBench` (42.9) |

---

### 4. WeMM-Video (Nov 2026, arXiv:2611.26409v1) — 123 项全模态基准开源状态全景

#### 板块 A：Omni-Modal Video（音视频联合，33 个 Benchmark — 最核心战场）

| 维度 | Benchmark | 开源状态与获取说明 | WeMM-9B (Think) | WeMM-35B-A3B (Inst / Think) | Gemini-3.0-Flash |
| :--- | :--- | :--- | :--- | :--- | :--- |
| **通用音视频理解 (17)** | Video-MME (w/ audio) | 🟢 开源 | 85.1 | 84.2 / **86.4** | 88.6 |
| | Video-MME-v2 (w/ audio) | 🟢 开源 (`MME-Benchmarks/Video-MME-v2`) | 51.6 | 47.5 / **54.9** | 63.2 |
| | Daily-Omni | 🟢 开源 | **83.6** | 81.5 / 83.4 | 82.4 |
| | WorldSense | 🟢 开源 | **63.4** | 59.6 / 62.7 | 63.8 |
| | AVUT Human | 🟢 开源 (`tsinghua-ee/AVUTBenchmark`) | 85.8 | 83.6 / **85.9** | 86.4 |
| | AV-SpeakerBench | 🟢 开源 (`plnguyen2908/AV-SpeakerBench`) | 71.1 | 66.5 / **72.6** | 75.9 |
| | Video-Holmes | 🟢 开源 | 61.3 | 63.2 / **63.4** | 71.2 |
| | OmniVideoBench | 🟢 开源 (`NJU-LINK/OmniVideoBench`) | 52.8 | 48.6 / **55.3** | 63.3 |
| | RivaBench | 🟢 开源 (`tsinghua-ee/RivaBench`) | 70.1 | 67.9 / **70.8** | 72.3 |
| | LVOmniBench | 🟢 开源 (`KD-TAO/LVOmniBench`) | 51.0 | 50.3 / **52.6** | 59.8 |
| | FutureOmni | 🟢 开源 (`OpenMOSS-Team/FutureOmni`) | 53.7 | **58.4** / 56.2 | 65.3 |
| | JointAVBench | 🟡 受限开源（HF `roverx12345/jointavbench` 需申请协议 / `WayneZENG/JointAVBench`） | 64.6 | **67.4** / 65.9 | 68.4 |
| | SciVideoBench | 🟢 开源 (`groundmore/scivideobench`) | 64.2 | 57.8 / **69.4** | 75.2 |
| | MMOU (test-mini) | 🟡 部分开源（主集 15k 题答案不公开需传 HF Space；**`test-mini` 5k 题已开源**：`nvidia/MMOU` + `sonalkum/MMOU-Videos`） | 71.7 | 71.4 / **74.5** | 84.7 |
| | OmniCompass-AV | 🟢 开源 (`VCLab-PolyU/OmniCompass`) | 42.7 | 41.5 / **46.3** | 50.8 |
| | EvaOmni | 🟢 开源 (`VisionXLab/EvaOmni`) | 50.7 | 48.8 / **57.8** | 66.4 |
| | OmniReasoningBench | 🟢 开源 (`mjuicem/OmniReasoningBench`) | 43.9 | 44.3 / **45.4** | 52.4 |
| **音视频幻觉 (2)** | AVHBench Judgement | 🟢 开源 | 80.0 | **80.3** / 80.0 | 78.5 |
| | SVHalluc | 🟢 开源（CVPR 2026 Oral 项目页发布） | **86.8** | 75.3 / 80.3 | 86.4 |
| **视频-音乐理解 (2)** | MUSIC-AVQA | 🟢 开源 | 79.3 | **79.6** / 79.5 | 76.2 |
| | HarmonySet | 🟡 受限开源（项目主页 `harmonyset.github.io` 公开框架与数据申请） | **5.98** | 5.63 / 5.97 | 5.73 |
| **音视频交互 (5)** | Qualcomm IVD | 🟡 受限开源（高通官网 / `Voxel51/qualcomm-interactive-video-dataset`，仅限科研许可下载） | 70.3 | 70.2 / **72.3** | 72.2 |
| | OmniVChat | 🟢 开源 (`Harland/OmniVChat`) | **49.5** | 44.8 / 48.9 | 54.5 |
| | ODU-Bench | 🟢 开源 (`qc316/odubench`) | 72.6 \| 75.6 | **74.2 \| 78.9** / 72.5 \| 77.8 | 72.2 \| 72.5 |
| | O-IN-Bench | 🟢 开源 (`xxayt/O-IN-Bench`) | 44.1 | 38.4 / **49.0** | 53.3 |
| | SocialOmni | 🟢 开源 (`alexisty/SocialOmni`) | 90.6 \| 59.5 \| 84.4 | 90.6 \| 43.5 \| 74.8 / **90.5 \| 62.0 \| 85.2** | 90.2 \| 79.5 \| 87.9 |
| **音视频详细描述 (7)** | Omni-Cloze | 🟢 开源 (`BoJack/Omni-Cloze`) | 41.5 | **44.2** / 42.6 | 34.3 |
| | video-SALMONN 2 testset | 🟢 开源 (`videoSALMONN2/video-SALMONN_2_testset`) | 30.9 ↓ | **27.5 ↓** / 28.3 ↓ | 37.7 ↓ |
| | UGCVideoCap | 🟢 开源 (`openinterx/UGC-VideoCap`) | 74.4 | **75.1** / 74.9 | 71.0 |
| | DVD-Bench (En) | 🟡 部分开源/待完全释放（出自 WeChatCV `D-ORCA`；已开源模型与代码，完整测试集以官方仓库释放为准） | 78.3 | 76.2 / **79.1** | 81.2 |
| | OmniCap-IF | 🟢 开源 (`NJU-LINK/OmniCap-IF`) | 76.7 \| 20.0 | 74.8 \| 16.9 / **79.1 \| 23.6** | 83.2 \| 31.1 |
| | DailyOmni (Caption-Based QA) | 🟢 开源（基于 Daily-Omni + AVoCaDO 评测协议） | 59.7 | 51.9 / **62.2** | 51.8 |
| | WorldSense (Caption-Based QA) | 🟢 开源（基于 WorldSense + AVoCaDO 评测协议） | 34.1 | 32.3 / **36.6** | 32.4 |

#### 板块 B：Silent Video（无声视频理解，32 个 Benchmark）

| 维度 | 🟢 完全开源 Benchmark | 🟡 受限开源 / 部分公开 Benchmark |
| :--- | :--- | :--- |
| **通用视频理解 (16)** | `Video-MME`、`Video-MME-v2`、`MVBench`、`Video-MMMU`、`MME-VideoOCR`、`TempCompass`、`NExT-QA`、`TOMATO`、`Video-IFBench` (`Alexislhb/Video-IFBench`)、`VidHalluc`、`VideoVista`、`MMVU`、`Video-Index` (`Video-Index/Video-Index`)、`Perception Test`、`TimeBlind` (`BaiqiL/TimeBlind`)、`Video-MME-Logical` (`Mrakas/video-mme-logical`) | *（注：`Perception Test` / `MMVU` 部分主测试集答案需传榜单，验证集全开源）* |
| **长视频理解 (5)** | `MLVU` (Dev)、`LVBench`、`LongVideoBench` (Val)、`MMBench-Video` | `EgoSchema`（🟡 完整测试集 5,000 题答案不公开需传榜单，仅公开 500 题 subset 答案） |
| **细粒度感知 (3)** | `MotionBench`、`TemporalBench`、`F-16-NBA` (`tsinghua-ee/F-16-NBA`) | — |
| **时序定位 (3)** | `TimeLens-Charades`、`TimeLens-ActivityNet`、`TimeLens-QVHighlights` (`TencentARC/TimeLens-Bench`) | — |
| **空间理解 (3)** | `PAI-Bench-U` (`shi-labs/physical-ai-bench-understanding`)、`MMSI-Video-Bench` (`rbler/MMSI-Video-Bench`)、`VSI-Bench` | — |
| **流式 / 多视频 (2)** | `OVO-Bench`、`CrossVid` (`chuntianli666/CrossVid`) | — |

#### 板块 C：Standalone Audio（独立音频，18 个 Benchmark）

| 维度 | 🟢 完全开源 Benchmark | 🟡 受限开源 / 部分公开 Benchmark |
| :--- | :--- | :--- |
| **通用音频理解 (5)** | `MMAU`（test-mini 开源，test-full 榜单评测）、`MMAU-Pro` (`gamma-lab-umd/MMAU-Pro`)、`MMAR`、`MMSU` | `DCase 2025 AQA (dev)`（🟡 HF `PeacefulData/2025_DCASE_AudioQA_Official` 为 Gated 需同意协议；dev 集公开，eval 集为竞赛提交） |
| **音乐理解 (3)** | `RUL-MuchoMusic`、`HumMusQA` (Zenodo `18462524`)、`MusTBench` (`sony/MusTBench`) | — |
| **语音识别 ASR (4)** | `VoxPopuli`、`LibriSpeech` (clean\|other) | `GigaSpeech`（🟡 需填写学术申请表获取下载凭据）、`WenetSpeech`（🟡 需在官方申请学术授权后下载） |
| **歌词识别 (2)** | `MIR-1K (vocal)` | `Opencpop`（🟡 需签学术许可申请下载） |
| **语音交互 (4)** | `VoiceBench`、`IFEval-Audio` (`AudioLLMs/AudioBench`)、`Speech-IFEval` (`kehanlu/Speech-IFEval`)、`Audio MultiChallenge` (`ScaleAI/audiomc`) | — |

#### 板块 D & E：静态图像（28 个）与纯文本（12 个）防退化验证套件

| 模态 | 🟢 完全开源 Benchmark | 🟡 受限开源 / 部分公开 Benchmark |
| :--- | :--- | :--- |
| **静态图像 (28)** | `MMMU`、`MMMU-Pro`、`MathVision`、`MathVista (mini)`、`DynaMath`、`ZEROBench` & `ZEROBench_sub` (`jonathan-roberts1/zerobench`)、`VisualPuzzles`、`RealWorldQA`、`MMStar`、`MMBench EN/CN-DEV-v1.1`（Dev 开源，Test 需传榜单）、`SimpleVQA` (`m-a-p/SimpleVQA`)、`CharXiv RQ`、`CC-OCR`、`AI2D_TEST`、`MMLongBench-Doc`、`OCRBench`、`DocVQA`、`ERQA` (`embodiedreasoning/ERQA`)、`CountBench`、`RefCOCO`、`EmbSpatialBench`、`CV-Bench`、`MIHBench` (`pgtrece/DAB`)、`TallyQA`、`MMIFEval` | `WorldVQA`（🟡 `moonshotai/WorldVQA` 因版权移除了 People 类，开源 3,000/3,500 题） |
| **纯文本 (12)** | `MMLU-Pro`、`MMLU-Redux`、`SuperGPQA`、`C-Eval` (Val/Dev 开源)、`IFEval`、`IFBench`、`CFBench`、`AA-LCR` (`ArtificialAnalysis/AA-LCR`)、`LongBench v2`、`HMMT Nov 25` (MathArena)、`IMOAnswerBench` | `GPQA`（🟡 HF Gated 开源，需防污染协议审批后下载） |

---

## 三、各论文使用的训练数据集整理

| 模型 | 阶段 1：音频模态对齐数据 | 阶段 2：音视频 SFT / 预训练数据 | 阶段 3：后训练 / RL 数据策略 |
| :--- | :--- | :--- | :--- |
| **video-SALMONN** | 端到端多任务混合训练（~1M 样本，全公开数据集） | Audio: `LibriSpeech`, `AudioCaps`<br>Visual: `LLaVA-150k`, `OCRVQA`, `TextCaps`, `NExT-QA`, `COCO` (5k spoken), `VideoChat` (11k)<br>AV: `Ego4D` (600h), `How2` (300h), `AVSD` | 无 RL；Unpaired Audio-Visual Mixing + Diversity Loss |
| **video-SALMONN 2 / 2+** | `LibriSpeech-960h` (ASR)<br>`AudioCaps` (AAC) | `FineVideo`、`CinePile`、`LLaVA-Video-178k` (~13k 富音频视频) | **MrDPO** → 用训练好的 7B 模型**重标注 100k 视频 Caption** 再做 SFT 蒸馏 |
| **video-SALMONN-o1** | `LibriSpeech-960h` + `AudioCaps` | 13k 富音频视频：~150k 常规 QA + 30k 推理密集型 QA（Gemini-1.5-pro 生成 + GPT-4o 质检） | **pDPO**（5k 视频采样 ~100k 完整路径对 + 100k 步骤级偏好对） |
| **video-SALMONN S** | `LibriSpeech-960h`, `CommonVoice`, `WavCaps`, `AudioCaps` | `FineVideo`、`CinePile`、`LLaVA-Video-178k` (~100k 采样) | 两阶段流式长记忆训练（1024帧 → 2048帧） |
| **video-SALMONN-R3** | `LibriSpeech-960h`, `CommonVoice`, `WavCaps`, `AudioCaps` | `LLaVA-Video-178k`（Gemini 2.5 Pro 重标注音视频 Caption） | **DAPO 端到端 RL**：`CinePile` + `CG-Bench`（过滤保留 ~110k 中等难度样本） |
| **WeMM-Video** | 渐进式三阶段预训练（~1.2T tokens，**内部+公开混合语料，未开源训练数据**） | **45.4% 联合音视频**；**37.7% Caption**（动作密集型精细视觉 Caption + 影视/短剧/直播带货全模态 Caption）；专用音频 + 跨媒体多视频/配乐/电商 + STEM & 音视频推理 QA | Multi-Teacher OPD → Anti-Repetition MrDPO → Specialist RL（含长上下文 RL） |

---

## 四、给新模型研发的评测落地方案建议

1. **第一梯队（论文主表必胜集 — 12 个全 🟢 开源榜，零获取门槛）**：
   - **通用音视频（6 个）**：`Video-MME (w/ audio)`、`Video-MME-v2 (w/ audio)`、`Daily-Omni`、`WorldSense`、`AVUT Human`、`OmniVideoBench`
   - **复杂推理与长视频（4 个）**：`Video-Holmes`、`RivaBench`、`LVOmniBench`、`SciVideoBench`（或 `OmniReasoningBench`）
   - **详细描述与幻觉（2 个）**：`video-SALMONN 2 testset`、`AVHBench`（或 `SVHalluc`）
2. **第二梯队（防视觉/音频退化证明集 — 8 个全 🟢 开源榜）**：
   - **无声视频（4 个）**：`Video-MME (w/o audio)`、`MLVU (Dev)`、`LVBench`、`Video-MMMU`
   - **独立音频（4 个）**：`MMAU-Pro`、`MMAR`、`MMSU`、`VoiceBench`
3. **第三梯队（按创新点专攻 + 避开闭源/高门槛坑）**：
   - 优先选择已完全开源的细分榜（如 `AV-SpeakerBench`、`Omni-Cloze`、`UGCVideoCap`、`OmniCap-IF`、`OmniVChat`、`ODU-Bench`、`O-IN-Bench`、`SocialOmni`、`F-16-NBA`、`TimeLens`），避免在未完全释放或需繁琐审批的数据集（如 `Presentation-QA`、`DVD-Bench`、`Qualcomm IVD`、`ELViM`）上卡进度。
   - 可直接复用 [Tencent/WeMM-Video](https://github.com/Tencent/WeMM-Video) 开源的评测与复现管线对齐对比。
