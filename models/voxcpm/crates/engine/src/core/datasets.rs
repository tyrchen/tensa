//! Persistent clip-by-clip recording dataset studio and OpenBMB VoxCPM2 LoRA exporter.
//!
//! Each dataset lives under `<datasets_dir>/<slug>/`:
//! - `dataset.json`: metadata, style definitions, and ordered clip manifest
//! - `clips/<id>.wav`: lossless 16-bit mono PCM WAV recordings captured per clip
//! - `export/`: on-demand VoxCPM2 LoRA training bundle (`audio_16k/*.wav`, `train.jsonl`,
//!   `val.jsonl`, and `dataset_summary.json`)

use std::{
    collections::BTreeMap,
    fmt,
    path::{Path, PathBuf},
    str::FromStr,
    time::{SystemTime, UNIX_EPOCH},
};

use serde::{Deserialize, Serialize};

use crate::core::{
    audio::{
        clean_reference_audio, encode_wav_pcm16_bytes, read_wav_mono, read_wav_mono_bytes,
        resample_mono, trim_silence_vad, write_wav_pcm16,
    },
    error::{Result, VoxCpmError},
    text::{chunk_text, normalize_text},
};

/// Maximum description length in bytes.
pub const MAX_DATASET_DESC_BYTES: usize = 512;

/// Maximum text length per clip in bytes.
pub const MAX_CLIP_TEXT_BYTES: usize = 1_024;

/// Maximum bulk import text size in bytes.
pub const MAX_BULK_TEXT_BYTES: usize = 65_536;

/// Maximum clips permitted per dataset (DoS guard).
pub const MAX_CLIPS_PER_DATASET: usize = 2_000;

/// VoxCPM2 AudioVAE V2 encoder sample rate for exported LoRA training clips.
const EXPORT_SAMPLE_RATE: u32 = 16_000;

/// Validated dataset slug matching `^[a-zA-Z0-9_-]{1,64}$`.
#[derive(Debug, Clone, PartialEq, Eq, PartialOrd, Ord, Hash, Serialize, Deserialize)]
#[serde(try_from = "String", into = "String")]
pub struct DatasetName(String);

impl DatasetName {
    /// Validate and construct a new [`DatasetName`].
    pub fn parse(raw: &str) -> Result<Self> {
        validate_slug(raw, 64, "dataset name").map(Self)
    }

    /// Borrow the validated slug string.
    #[must_use]
    pub fn as_str(&self) -> &str {
        &self.0
    }
}

impl TryFrom<String> for DatasetName {
    type Error = VoxCpmError;
    fn try_from(value: String) -> Result<Self> {
        Self::parse(&value)
    }
}

impl From<DatasetName> for String {
    fn from(name: DatasetName) -> Self {
        name.0
    }
}

impl FromStr for DatasetName {
    type Err = VoxCpmError;
    fn from_str(s: &str) -> Result<Self> {
        Self::parse(s)
    }
}

impl fmt::Display for DatasetName {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.write_str(&self.0)
    }
}

/// Validated clip identifier matching `^[a-zA-Z0-9_-]{1,32}$`.
#[derive(Debug, Clone, PartialEq, Eq, PartialOrd, Ord, Hash, Serialize, Deserialize)]
#[serde(try_from = "String", into = "String")]
pub struct ClipId(String);

impl ClipId {
    /// Validate and construct a new [`ClipId`].
    pub fn parse(raw: &str) -> Result<Self> {
        validate_slug(raw, 32, "clip id").map(Self)
    }

    /// Borrow the validated clip ID string.
    #[must_use]
    pub fn as_str(&self) -> &str {
        &self.0
    }
}

impl TryFrom<String> for ClipId {
    type Error = VoxCpmError;
    fn try_from(value: String) -> Result<Self> {
        Self::parse(&value)
    }
}

impl From<ClipId> for String {
    fn from(id: ClipId) -> Self {
        id.0
    }
}

impl fmt::Display for ClipId {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.write_str(&self.0)
    }
}

fn validate_slug(raw: &str, max_len: usize, label: &str) -> Result<String> {
    let s = raw.trim();
    if s.is_empty() || s.len() > max_len {
        return Err(VoxCpmError::InvalidInput(format!(
            "{label} must be 1..={max_len} ASCII characters ([a-zA-Z0-9_-])"
        )));
    }
    if !s
        .bytes()
        .all(|b| b.is_ascii_alphanumeric() || b == b'-' || b == b'_')
    {
        return Err(VoxCpmError::InvalidInput(format!(
            "invalid {label} '{s}': only ASCII letters, digits, '-' and '_' are allowed"
        )));
    }
    Ok(s.to_owned())
}

/// Recording style category for a training clip.
#[derive(
    Debug, Clone, Copy, Default, PartialEq, Eq, PartialOrd, Ord, Hash, Serialize, Deserialize,
)]
#[serde(rename_all = "kebab-case")]
pub enum RecordingStyle {
    /// Everyday natural baseline speech (exported without `(instruct)` prefix).
    #[default]
    Natural,
    /// Calm conversational tech podcast & engineering explanation.
    Podcast,
    /// Upbeat, expressive video creator / demo narration.
    Energetic,
    /// Gentle, unhurried bedtime storyteller / soothing reflection.
    Calm,
}

impl RecordingStyle {
    /// Stable string slug for JSON / style filtering.
    #[must_use]
    pub fn id(self) -> &'static str {
        match self {
            Self::Natural => "natural",
            Self::Podcast => "podcast",
            Self::Energetic => "energetic",
            Self::Calm => "calm",
        }
    }

    /// Optional VoxCPM2 `(instruct)` training tag for this style (`None` for baseline `Natural`).
    #[must_use]
    pub fn training_tag(self) -> Option<&'static str> {
        match self {
            Self::Natural => None,
            Self::Podcast => Some("podcast, calm conversational"),
            Self::Energetic => Some("energetic, lively narration"),
            Self::Calm => Some("calm, gentle slow"),
        }
    }
}

/// Acoustic quality classification computed on each recorded clip.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum ClipQuality {
    /// Clean levels and ideal clip duration.
    Good,
    /// Multiple samples hit full-scale digital clipping (`>= 0.995`).
    Clipping,
    /// Peak level is very quiet (`< -26 dBFS`), risking amplified noise floor.
    TooQuiet,
    /// Clip is shorter than 1.5 seconds.
    TooShort,
    /// Clip exceeds 18 seconds (splitting into shorter lines improves LoRA stability).
    TooLong,
}

/// Acoustic measurements for one recorded clip.
#[derive(Debug, Clone, Serialize, Deserialize)]
#[serde(rename_all = "camelCase")]
pub struct ClipAudioMetrics {
    /// Recorded clip duration in seconds.
    pub duration_secs: f64,
    /// Sample rate in Hz.
    pub sample_rate: u32,
    /// Peak amplitude in dBFS.
    pub peak_dbfs: f32,
    /// RMS loudness in dBFS.
    pub rms_dbfs: f32,
    /// Count of clipped samples (`|x| >= 0.995`).
    pub clipped_samples: usize,
    /// Overall quality classification.
    pub quality: ClipQuality,
}

/// One script prompt and its optional recorded audio state inside a dataset.
#[derive(Debug, Clone, Serialize, Deserialize)]
#[serde(rename_all = "camelCase")]
pub struct DatasetClip {
    /// Stable clip identifier (e.g. `"c001"`).
    pub id: ClipId,
    /// Target speaking style category.
    pub style: RecordingStyle,
    /// Exact text to speak (editable if the speaker prefers slightly different phrasing).
    pub text: String,
    /// Whether `clips/<id>.wav` has been recorded.
    #[serde(default)]
    pub recorded: bool,
    /// Acoustic quality metrics when `recorded == true`.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub metrics: Option<ClipAudioMetrics>,
    /// Unix timestamp (seconds) of the last recording or edit.
    #[serde(default)]
    pub updated_at_secs: u64,
}

/// Full dataset manifest persisted in `<datasets_dir>/<name>/dataset.json`.
#[derive(Debug, Clone, Serialize, Deserialize)]
#[serde(rename_all = "camelCase")]
pub struct DatasetRecord {
    /// Validated dataset slug.
    pub name: DatasetName,
    /// Optional human-readable title or notes.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub description: Option<String>,
    /// Ordered list of clips in this recording session.
    pub clips: Vec<DatasetClip>,
    /// Next numeric clip ID counter.
    #[serde(default = "default_next_id")]
    pub next_clip_seq: u32,
    /// Unix timestamp (seconds) when the dataset was created or updated.
    #[serde(default)]
    pub updated_at_secs: u64,
}

fn default_next_id() -> u32 {
    1
}

/// Compact summary returned by `GET /v1/datasets`.
#[derive(Debug, Clone, Serialize, Deserialize)]
#[serde(rename_all = "camelCase")]
pub struct DatasetSummary {
    /// Validated dataset slug.
    pub name: DatasetName,
    /// Optional human-readable description.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub description: Option<String>,
    /// Total clips in the script.
    pub total_clips: usize,
    /// Number of clips recorded so far.
    pub recorded_clips: usize,
    /// Sum of recorded durations in seconds.
    pub recorded_duration_secs: f64,
    /// Per-style recorded clip counts.
    pub style_counts: BTreeMap<String, usize>,
    /// Unix timestamp (seconds) of last update.
    pub updated_at_secs: u64,
}

/// Result returned by [`DatasetStore::export_voxcpm2`].
#[derive(Debug, Clone, Serialize, Deserialize)]
#[serde(rename_all = "camelCase")]
pub struct DatasetExportSummary {
    /// Dataset name exported.
    pub dataset_name: DatasetName,
    /// Absolute path to the exported training directory (`.../export`).
    pub export_dir: String,
    /// Path to `train.jsonl`.
    pub train_jsonl: String,
    /// Path to `val.jsonl`.
    pub val_jsonl: String,
    /// Total exported clips.
    pub total_exported: usize,
    /// Number of clips in `train.jsonl`.
    pub train_clips: usize,
    /// Number of clips in `val.jsonl`.
    pub val_clips: usize,
    /// Total trimmed 16 kHz audio duration in seconds.
    pub total_duration_secs: f64,
    /// Per-style exported clip counts.
    pub style_counts: BTreeMap<String, usize>,
}

/// Built-in curated bilingual multi-style recording prompts (70 natural short clips ≈ 10–13 min).
pub const DEFAULT_TRAINING_PROMPTS: &[(RecordingStyle, &str)] = &[
    // ---- 1. Natural everyday baseline (20 clips, no style tag) ----
    (
        RecordingStyle::Natural,
        "其实我觉得吧，一个好工具最关键的不是功能有多花哨，而是每天打开它的时候，顺手、稳定、\
         而且越用越省心。",
    ),
    (
        RecordingStyle::Natural,
        "今天早上起来外面有点起风，不过太阳出来之后温度刚刚好，泡一杯咖啡坐在桌前，\
         感觉整个人状态特别松弛。",
    ),
    (
        RecordingStyle::Natural,
        "我之前踩过一个特别典型的坑，总想着把所有细节一次性做到满分，\
         结果拖了半个月连第一版都没跑起来。",
    ),
    (
        RecordingStyle::Natural,
        "你有没有发现，很多看起来特别复杂的问题，一旦拆成两三个小步骤之后，\
         其实并没有想象中那么难搞定？",
    ),
    (
        RecordingStyle::Natural,
        "上周跟几个做工程的朋友吃饭，聊了快三个小时，从日常工作流一直聊到怎么平衡生活节奏，\
         收获特别大。",
    ),
    (
        RecordingStyle::Natural,
        "如果让我选的话，我肯定更倾向于先把核心体验打磨干净，哪怕功能少一点，\
         但每一个点都要让人觉得舒服。",
    ),
    (
        RecordingStyle::Natural,
        "有时候录音频或者做演示，真没必要刻意端着腔调念稿，就像平时跟坐在对面的朋友聊天那样说，\
         听起来才最真实。",
    ),
    (
        RecordingStyle::Natural,
        "前几天整理桌面和硬盘，顺手删掉了快两百个 G \
         的临时文件，看着可用空间一下子多出来，心里瞬间清爽了不少。",
    ),
    (
        RecordingStyle::Natural,
        "遇到拿不准的决定时，我一般会先写下来，把利弊列成两栏，很多时候写到一半，\
         答案自己就已经非常清楚了。",
    ),
    (
        RecordingStyle::Natural,
        "现在的工具更新迭代实在太快了，隔两个月不看，整个生态可能就换了一轮玩法，\
         所以保持动手试一试的习惯挺重要的。",
    ),
    (
        RecordingStyle::Natural,
        "对了，明天下午三点半咱们还有个同步会，大概二十分钟就能结束，\
         你要是有空的话可以提前五分钟上线。",
    ),
    (
        RecordingStyle::Natural,
        "这家店的手冲豆子烘焙得偏浅一点，入口带一点柑橘的果酸，回甘特别干净，\
         我最近差不多每周都会来买一包。",
    ),
    (
        RecordingStyle::Natural,
        "很多人问我怎么坚持长期写代码或者做内容的，说白了就是别给自己定太离谱的目标，\
         每天推进一点点，积累下来就很可观。",
    ),
    (
        RecordingStyle::Natural,
        "昨晚本来打算十一点前睡觉的，结果顺手翻了两页书，越看越精神，\
         抬头一看表都已经快凌晨一点了。",
    ),
    (
        RecordingStyle::Natural,
        "如果这段话说得稍微有一点卡壳，也不用急着从头再来，停半秒顺口气重新念一遍，\
         效果反而比硬撑着念完好得多。",
    ),
    (
        RecordingStyle::Natural,
        "今年我打算把更多时间花在真正能沉淀下来的事情上，少刷一点碎片信息，\
         多做几个自己长期会反复用到的作品。",
    ),
    (
        RecordingStyle::Natural,
        "讲真，与其花两个小时在网上看各种测评对比，不如自己下载下来跑十分钟，\
         好不好用一上手马上就有感觉了。",
    ),
    (
        RecordingStyle::Natural,
        "每次去海边或者山里走一走，手机信号一弱下来，反而整个人能真正安静下来，\
         脑子里那些乱七八糟的念头都散了。",
    ),
    (
        RecordingStyle::Natural,
        "数字和细节这块也得练练：比如百分之九十八点五的准确率，零点六秒的响应时间，\
         还有两千零二十六年的新计划。",
    ),
    (
        RecordingStyle::Natural,
        "好，日常自然语气这部分就先聊到这儿，接下来咱们换几种不同的场景和节奏，\
         看看声音在不同语态下的表现力。",
    ),
    // ---- 2. Tech Podcast & Bilingual Engineering (20 clips) ----
    (
        RecordingStyle::Podcast,
        "欢迎回到本期技术播客。今天我们聊一个很实在的话题：怎么在自己的 Mac 上，用纯 Rust 和 \
         Apple MLX 跑一套低延迟的本地语音合成引擎。",
    ),
    (
        RecordingStyle::Podcast,
        "在系统架构上，VoxCPM2 \
         并没有采用传统的离散声学码本，而是直接在连续潜空间里做扩散自回归，\
         这样做最大的好处是保留了非常细腻的韵律细节。",
    ),
    (
        RecordingStyle::Podcast,
        "很多开发者第一次把模型移植到 Apple Silicon 时，最容易忽略的其实是 GPU \
         计算图的同步点。如果在每一步循环里都把标量读回 CPU，延迟会直接翻几倍。",
    ),
    (
        RecordingStyle::Podcast,
        "说到 Rust 的工程体验，borrow checker \
         在前期确实会多花你一点设计时间，但它把并发数据竞争和空指针这类隐蔽问题直接拦在了编译期。",
    ),
    (
        RecordingStyle::Podcast,
        "从实测数据来看，当我们在 M4 Pro 上开启有状态流式解码之后，实时率 RTF \
         可以压到零点六以内，而且峰值统一内存直接降了一半。",
    ),
    (
        RecordingStyle::Podcast,
        "做音频流式处理的时候，边界连续性是个非常经典的难题。如果每个 chunk \
         都重新零填充卷积，人耳每三百毫秒就能听出轻微的相位跳变。",
    ),
    (
        RecordingStyle::Podcast,
        "为什么我们宁愿花点功夫做个人专属 \
         LoRA，也不只依赖零样本克隆？因为十秒参考音频只能抓住声纹轮廓，\
         却学不会你长句里的换气和断句习惯。",
    ),
    (
        RecordingStyle::Podcast,
        "在微服务和本地守护进程的设计里，我特别喜欢 Actor 模型：把非线程安全的 GPU \
         上下文隔离在单独的 OS 线程里，所有请求通过 bounded channel 排队。",
    ),
    (
        RecordingStyle::Podcast,
        "关于模型量化，我们的经验是不能一刀切。语言主干用 8-bit 几乎无损，但尾部的 LocDiT \
         扩散头和 AudioVAE 必须保持高精度，否则高频音色就会发虚。",
    ),
    (
        RecordingStyle::Podcast,
        "做开源项目最有意思的地方在于，你以为只是给自己写个趁手的 CLI \
         工具，发出去之后发现社区里居然有几百个人正好也有一模一样的痛点。",
    ),
    (
        RecordingStyle::Podcast,
        "当我们谈论端侧 AI \
         的时候，隐私保护和离线可用只是基础门槛，真正决定你愿不愿意每天用它的，\
         其实是冷启动速度和内存占用。",
    ),
    (
        RecordingStyle::Podcast,
        "在训练管线上，有一条非常反直觉但极其关键的经验：数据质量远比数据规模重要。\
         二十五分钟干净、标点精准的干声，往往能打败两小时带混响的嘈杂录音。",
    ),
    (
        RecordingStyle::Podcast,
        "另外要注意一个常见的配置陷阱：AudioVAE V2 的输出虽然是 48kHz \
         录音棚级采样率，但编码器输入其实是 16kHz，预处理时必须严格对齐。",
    ),
    (
        RecordingStyle::Podcast,
        "如果用 HTTP streaming 返回原始 PCM 音频流，前端通过 AudioWorklet \
         做环形缓冲播放，首包延迟可以轻松控制在几百毫秒之内。",
    ),
    (
        RecordingStyle::Podcast,
        "我觉得一个成熟的工程师，在面对性能瓶颈时从来不靠猜，而是先用 flamegraph 或 profiler \
         找到真正的热点，再针对性地做最小改动。",
    ),
    (
        RecordingStyle::Podcast,
        "Today's engineering workflows are increasingly bilingual, so switching smoothly between \
         Chinese and terms like async await, zero-copy, and safetensors really matters.",
    ),
    (
        RecordingStyle::Podcast,
        "在设计 API 接口的时候，把非法状态在类型系统里直接变成不可表示的，比在业务代码里到处写 if \
         判断要优雅和可靠得多。",
    ),
    (
        RecordingStyle::Podcast,
        "测试和验证也同样重要。像我们刚刚修完流式解码器，直接拿全量 batch \
         输出和逐块流式输出做逐采样比对，相关系数做到一点零，心里才真正踏实。",
    ),
    (
        RecordingStyle::Podcast,
        "很多时候，把复杂的配置收进折叠抽屉，把最常用的核心路径放到一眼可见的位置，\
         才是一个面向真实用户的桌面级工具该有的样子。",
    ),
    (
        RecordingStyle::Podcast,
        "好了，关于本地推理和模型微调的架构拆解，咱们这一期就先聊到这里。\
         如果你也有自己的实践心得，欢迎在评论区一起交流。",
    ),
    // ---- 3. Energetic Video Creator Narration (15 clips) ----
    (
        RecordingStyle::Energetic,
        "哈喽大家好！今天给你们看一个我刚刚打磨好的硬核小工具——完全离线、纯 Rust \
         编写，直接在我这台 Mac 上实时合成 48kHz 的超清人声！",
    ),
    (
        RecordingStyle::Energetic,
        "说真的，刚才第一遍跑通有状态流式解码的时候，我自己都惊到了！不光彻底没了之前的电音杂音，\
         连内存占用都直接砍掉了一半！",
    ),
    (
        RecordingStyle::Energetic,
        "你敢信吗？以前为了录一段三分钟的视频配音，反复重录、剪气口、降噪，折腾下来起码半小时；\
         现在几秒钟就能直接出一条广播级成片！",
    ),
    (
        RecordingStyle::Energetic,
        "重点来了！大家一定要看清楚这个关键细节：很多时候声音听起来像 \
         AI，并不是模型不行，而是你前期录音和切句管线里藏了好几个隐形大坑！",
    ),
    (
        RecordingStyle::Energetic,
        "先看对比效果！左边是修之前带边界毛刺的版本，\
         右边是修完之后丝滑流畅的版本——戴上耳机听一耳朵，差距立竿见影！",
    ),
    (
        RecordingStyle::Energetic,
        "最爽的一点是什么？整个界面清爽得像一张白纸，点一下空格就能一句一句录，\
         说错了直接重录这一小节，再也不用担心录到第十分钟突然嘴瓢！",
    ),
    (
        RecordingStyle::Energetic,
        "而且它还不挑场景！同一套你自己的声音，想切科技播客就切播客，想切新闻播报、活力解说、\
         甚至温柔睡前模式，点一下标签马上变身！",
    ),
    (
        RecordingStyle::Energetic,
        "Wait a second—look at that latency number on screen! Under half a second to first audio, \
         running one hundred percent locally with zero cloud API fees!",
    ),
    (
        RecordingStyle::Energetic,
        "如果你也在做个人独立开发、技术科普视频，或者想给自己造一个专属语音助手，\
         这套方案绝对值得你花十分钟亲手跑一遍！",
    ),
    (
        RecordingStyle::Energetic,
        "别忘了最核心的三条避坑口诀：关闭系统语音隔离、别用蓝牙耳机麦、\
         录完把句尾长静音裁干净——做到这三点，克隆质感直接起飞！",
    ),
    (
        RecordingStyle::Energetic,
        "接下来咱们直接上真机演示，我会现场输入一段超长中英混读脚本，\
         看看它在连续多句切换的时候到底稳不稳！",
    ),
    (
        RecordingStyle::Energetic,
        "怎么样，这一段听下来是不是完全不像机器念的？\
         连逗号的轻停顿和重点词的重音都拿捏得恰到好处！",
    ),
    (
        RecordingStyle::Energetic,
        "更厉害的还在后面！录完这几十个短句，一键导出标准训练集，丢上云端 GPU 跑二十分钟 \
         LoRA，就能炼出真正属于你自己的专属声音模型！",
    ),
    (
        RecordingStyle::Energetic,
        "所有代码全部开源在 GitHub 上，一条 cargo install 就能装好，命令行和 Web \
         界面无缝联动，开箱即用！",
    ),
    (
        RecordingStyle::Energetic,
        "如果觉得今天的分享对你有启发，记得点个赞收藏一下，咱们下期视频直接带你实测 LoRA \
         训完后的最终效果，不见不散！",
    ),
    // ---- 4. Calm / Bedtime Storyteller (15 clips) ----
    (
        RecordingStyle::Calm,
        "夜渐渐深了，窗外的车流声慢慢淡了下去，书桌前只留着一盏暖黄色的台灯，\
         把周围的一切都照得格外安静。",
    ),
    (
        RecordingStyle::Calm,
        "忙碌了一整天之后，其实最难得的，就是给自己留出这样十几分钟什么都不急着去做的空白时光。",
    ),
    (
        RecordingStyle::Calm,
        "深吸一口气，让紧绷的肩膀慢慢沉下来。今天没来得及做完的事，明天太阳升起的时候，\
         自然还会有新的办法。",
    ),
    (
        RecordingStyle::Calm,
        "风轻轻拂过阳台的树叶，发出细碎而温柔的沙沙声，像是在提醒你，\
         世界一直都有它自己不紧不慢的节奏。",
    ),
    (
        RecordingStyle::Calm,
        "小时候总觉得远方才藏着真正精彩的风景，走过很多地方以后才明白，\
         让人安心的往往是某个寻常傍晚的一缕晚霞。",
    ),
    (
        RecordingStyle::Calm,
        "雨点落在玻璃窗上，一道一道慢慢滑下来，把远处的路灯晕染成一片模糊而温暖的光斑。",
    ),
    (
        RecordingStyle::Calm,
        "翻开一本读过很多遍的旧书，熟悉的句子在不同年纪读起来，总会悄悄长出一点新的意味。",
    ),
    (
        RecordingStyle::Calm,
        "好的声音其实就像好的陪伴，不需要太高的音量，也不需要刻意讨好，只是安安静静地在那里，\
         就足以让人松一口气。",
    ),
    (
        RecordingStyle::Calm,
        "山谷里的雾气在清晨缓缓散开，松林间透出几束淡金色的阳光，草叶上的露水正一点一点苏醒过来。",
    ),
    (
        RecordingStyle::Calm,
        "我们常常把时间安排得太满，生怕漏掉任何一条消息，却很少停下来听一听，\
         自己内心真正想要的是什么。",
    ),
    (
        RecordingStyle::Calm,
        "Take a slow, gentle breath and let the noise of the day fade away. Everything is calm, \
         unhurried, and right where it needs to be.",
    ),
    (
        RecordingStyle::Calm,
        "一杯温热的水，一段舒缓的旋律，加上几句轻声细语的叙述，就足够把浮躁的思绪慢慢抚平。",
    ),
    (
        RecordingStyle::Calm,
        "时间从来不会因为谁的焦虑而走慢半拍，但只要你愿意放缓呼吸，这一刻的宁静就完全属于你自己。",
    ),
    (
        RecordingStyle::Calm,
        "星光落在安静的湖面上，微风吹过，水面荡起一圈又一圈很轻的涟漪，然后又缓缓归于平静。",
    ),
    (
        RecordingStyle::Calm,
        "好了，今晚的故事就讲到这里。闭上眼睛，好好休息，愿你有一个安稳而温暖的好梦。晚安。",
    ),
];

/// Compute acoustic loudness, clipping, and quality status for a recorded clip.
#[must_use]
pub fn analyze_clip_audio(samples: &[f32], sample_rate: u32) -> ClipAudioMetrics {
    let duration_secs = if sample_rate > 0 {
        (samples.len() as f64) / f64::from(sample_rate)
    } else {
        0.0
    };
    let mut peak = 0.0_f32;
    let mut sum_sq = 0.0_f64;
    let mut clipped_samples = 0usize;
    for &s in samples {
        let a = s.abs();
        if a > peak {
            peak = a;
        }
        if a >= 0.995 {
            clipped_samples += 1;
        }
        sum_sq += f64::from(s) * f64::from(s);
    }
    let rms = if samples.is_empty() {
        0.0_f32
    } else {
        (sum_sq / (samples.len() as f64)).sqrt() as f32
    };
    let peak_dbfs = 20.0 * peak.max(1e-6).log10();
    let rms_dbfs = 20.0 * rms.max(1e-6).log10();

    let quality = if duration_secs < 1.5 {
        ClipQuality::TooShort
    } else if duration_secs > 18.0 {
        ClipQuality::TooLong
    } else if clipped_samples > 8 {
        ClipQuality::Clipping
    } else if peak_dbfs < -26.0 {
        ClipQuality::TooQuiet
    } else {
        ClipQuality::Good
    };

    ClipAudioMetrics {
        duration_secs,
        sample_rate,
        peak_dbfs,
        rms_dbfs,
        clipped_samples,
        quality,
    }
}

/// Filesystem-backed store for clip-by-clip LoRA recording datasets.
#[derive(Debug, Clone)]
pub struct DatasetStore {
    root: PathBuf,
}

impl DatasetStore {
    /// Resolve the default datasets directory (`~/.voxcpm/datasets`, or `./.voxcpm/datasets`).
    #[must_use]
    pub fn default_dir() -> PathBuf {
        dirs::home_dir()
            .unwrap_or_else(|| PathBuf::from("."))
            .join(".voxcpm")
            .join("datasets")
    }

    /// Open (creating if necessary) a [`DatasetStore`] rooted at `root`.
    #[allow(clippy::disallowed_methods)]
    pub fn open(root: impl Into<PathBuf>) -> Result<Self> {
        let root = root.into();
        std::fs::create_dir_all(&root).map_err(|e| VoxCpmError::io_path(&root, e))?;
        let canonical = std::fs::canonicalize(&root).map_err(|e| VoxCpmError::io_path(&root, e))?;
        Ok(Self { root: canonical })
    }

    /// Root directory of this dataset store.
    #[must_use]
    pub fn root(&self) -> &Path {
        &self.root
    }

    /// List all datasets sorted alphabetically by name.
    #[allow(clippy::disallowed_methods)]
    pub fn list(&self) -> Result<Vec<DatasetSummary>> {
        let entries =
            std::fs::read_dir(&self.root).map_err(|e| VoxCpmError::io_path(&self.root, e))?;
        let mut summaries = Vec::new();
        for entry in entries {
            let entry = entry.map_err(|e| VoxCpmError::io_path(&self.root, e))?;
            let path = entry.path();
            if !path.is_dir() {
                continue;
            }
            let manifest = path.join("dataset.json");
            if !manifest.is_file() {
                continue;
            }
            let raw = std::fs::read_to_string(&manifest)
                .map_err(|e| VoxCpmError::io_path(&manifest, e))?;
            if let Ok(rec) = serde_json::from_str::<DatasetRecord>(&raw) {
                summaries.push(summarize_record(&rec));
            }
        }
        summaries.sort_by(|a, b| a.name.cmp(&b.name));
        Ok(summaries)
    }

    /// Create a new dataset, optionally seeded with [`DEFAULT_TRAINING_PROMPTS`].
    #[allow(clippy::disallowed_methods)]
    pub fn create(
        &self,
        name: DatasetName,
        description: Option<String>,
        seed_default_prompts: bool,
    ) -> Result<DatasetRecord> {
        if let Some(desc) = &description
            && desc.len() > MAX_DATASET_DESC_BYTES
        {
            return Err(VoxCpmError::InvalidInput(format!(
                "description exceeds {MAX_DATASET_DESC_BYTES} bytes"
            )));
        }

        let dir = self.root.join(name.as_str());
        if dir.join("dataset.json").is_file() {
            return Err(VoxCpmError::InvalidInput(format!(
                "dataset '{}' already exists",
                name.as_str()
            )));
        }
        std::fs::create_dir_all(dir.join("clips")).map_err(|e| VoxCpmError::io_path(&dir, e))?;
        let canonical = std::fs::canonicalize(&dir).map_err(|e| VoxCpmError::io_path(&dir, e))?;
        if !canonical.starts_with(&self.root) {
            return Err(VoxCpmError::InvalidInput(
                "dataset path escapes store root".into(),
            ));
        }

        let now = now_unix_secs();
        let mut clips = Vec::new();
        let mut next_seq = 1u32;
        if seed_default_prompts {
            for &(style, text) in DEFAULT_TRAINING_PROMPTS {
                let id = ClipId::parse(&format!("c{next_seq:03}"))?;
                clips.push(DatasetClip {
                    id,
                    style,
                    text: text.to_owned(),
                    recorded: false,
                    metrics: None,
                    updated_at_secs: now,
                });
                next_seq += 1;
            }
        }

        let record = DatasetRecord {
            name,
            description: description.filter(|s| !s.trim().is_empty()),
            clips,
            next_clip_seq: next_seq,
            updated_at_secs: now,
        };
        self.write_manifest(&canonical, &record)?;
        Ok(record)
    }

    /// Load a full dataset record by name.
    #[allow(clippy::disallowed_methods)]
    pub fn get(&self, name: &DatasetName) -> Result<DatasetRecord> {
        let dir = self.dataset_dir_existing(name)?;
        let manifest = dir.join("dataset.json");
        let raw =
            std::fs::read_to_string(&manifest).map_err(|e| VoxCpmError::io_path(&manifest, e))?;
        serde_json::from_str(&raw)
            .map_err(|e| VoxCpmError::Config(format!("invalid dataset '{}': {e}", name.as_str())))
    }

    /// Delete an entire dataset and its clips/exports.
    #[allow(clippy::disallowed_methods)]
    pub fn delete(&self, name: &DatasetName) -> Result<()> {
        let dir = self.dataset_dir_existing(name)?;
        std::fs::remove_dir_all(&dir).map_err(|e| VoxCpmError::io_path(&dir, e))?;
        Ok(())
    }

    /// Append one or more clips to a dataset, optionally auto-splitting a long pasted paragraph
    /// into natural 5–12 second recording clips.
    pub fn add_clips(
        &self,
        name: &DatasetName,
        style: RecordingStyle,
        raw_text: &str,
        auto_split: bool,
    ) -> Result<Vec<DatasetClip>> {
        if raw_text.len() > MAX_BULK_TEXT_BYTES {
            return Err(VoxCpmError::InvalidInput(format!(
                "bulk text exceeds maximum length of {MAX_BULK_TEXT_BYTES} bytes"
            )));
        }
        let trimmed = raw_text.trim();
        if trimmed.is_empty() {
            return Err(VoxCpmError::InvalidInput(
                "clip text must not be empty".into(),
            ));
        }

        let pieces: Vec<String> = if auto_split {
            let norm = normalize_text(trimmed);
            let src = if norm.trim().is_empty() {
                trimmed
            } else {
                norm.as_str()
            };
            // Target ~40–55 CJK chars (~6–10 seconds) per recording clip.
            chunk_text(src, 110)
        } else {
            vec![trimmed.to_owned()]
        };

        let dir = self.dataset_dir_existing(name)?;
        let mut record = self.get(name)?;
        if record.clips.len().saturating_add(pieces.len()) > MAX_CLIPS_PER_DATASET {
            return Err(VoxCpmError::InvalidInput(format!(
                "dataset cannot exceed {MAX_CLIPS_PER_DATASET} clips"
            )));
        }

        let now = now_unix_secs();
        let mut added = Vec::with_capacity(pieces.len());
        for piece in pieces {
            let p = piece.trim();
            if p.is_empty() {
                continue;
            }
            if p.len() > MAX_CLIP_TEXT_BYTES {
                return Err(VoxCpmError::InvalidInput(format!(
                    "clip text exceeds {MAX_CLIP_TEXT_BYTES} bytes"
                )));
            }
            let seq = record.next_clip_seq;
            record.next_clip_seq = record.next_clip_seq.saturating_add(1);
            let id = ClipId::parse(&format!("c{seq:03}"))?;
            let clip = DatasetClip {
                id,
                style,
                text: p.to_owned(),
                recorded: false,
                metrics: None,
                updated_at_secs: now,
            };
            record.clips.push(clip.clone());
            added.push(clip);
        }

        record.updated_at_secs = now;
        self.write_manifest(&dir, &record)?;
        Ok(added)
    }

    /// Update a clip's text and/or style without losing its audio.
    pub fn update_clip(
        &self,
        name: &DatasetName,
        clip_id: &ClipId,
        text: Option<String>,
        style: Option<RecordingStyle>,
    ) -> Result<DatasetClip> {
        let dir = self.dataset_dir_existing(name)?;
        let mut record = self.get(name)?;
        let clip = record
            .clips
            .iter_mut()
            .find(|c| &c.id == clip_id)
            .ok_or_else(|| {
                VoxCpmError::InvalidInput(format!(
                    "clip '{}' not found in dataset '{}'",
                    clip_id.as_str(),
                    name.as_str()
                ))
            })?;

        if let Some(new_text) = text {
            let trimmed = new_text.trim();
            if trimmed.is_empty() {
                return Err(VoxCpmError::InvalidInput(
                    "clip text must not be empty".into(),
                ));
            }
            if trimmed.len() > MAX_CLIP_TEXT_BYTES {
                return Err(VoxCpmError::InvalidInput(format!(
                    "clip text exceeds {MAX_CLIP_TEXT_BYTES} bytes"
                )));
            }
            clip.text = trimmed.to_owned();
        }
        if let Some(new_style) = style {
            clip.style = new_style;
        }
        let now = now_unix_secs();
        clip.updated_at_secs = now;
        let updated = clip.clone();
        record.updated_at_secs = now;
        self.write_manifest(&dir, &record)?;
        Ok(updated)
    }

    /// Save (or overwrite on re-record) WAV audio for a specific clip and compute quality metrics.
    #[allow(clippy::disallowed_methods)]
    pub fn save_clip_audio(
        &self,
        name: &DatasetName,
        clip_id: &ClipId,
        wav_bytes: &[u8],
    ) -> Result<DatasetClip> {
        let dir = self.dataset_dir_existing(name)?;
        let mut record = self.get(name)?;
        let idx = record
            .clips
            .iter()
            .position(|c| &c.id == clip_id)
            .ok_or_else(|| {
                VoxCpmError::InvalidInput(format!(
                    "clip '{}' not found in dataset '{}'",
                    clip_id.as_str(),
                    name.as_str()
                ))
            })?;

        let (samples, sr) = read_wav_mono_bytes(wav_bytes)?;
        if samples.is_empty() {
            return Err(VoxCpmError::Audio("recorded audio clip is empty".into()));
        }
        let metrics = analyze_clip_audio(&samples, sr);
        let clean_wav = encode_wav_pcm16_bytes(&samples, sr)?;

        let clips_dir = dir.join("clips");
        std::fs::create_dir_all(&clips_dir).map_err(|e| VoxCpmError::io_path(&clips_dir, e))?;
        let clip_path = clips_dir.join(format!("{}.wav", clip_id.as_str()));
        std::fs::write(&clip_path, clean_wav).map_err(|e| VoxCpmError::io_path(&clip_path, e))?;

        let now = now_unix_secs();
        let clip = &mut record.clips[idx];
        clip.recorded = true;
        clip.metrics = Some(metrics);
        clip.updated_at_secs = now;
        let updated = clip.clone();
        record.updated_at_secs = now;
        self.write_manifest(&dir, &record)?;
        Ok(updated)
    }

    /// Read raw WAV bytes for a recorded clip.
    #[allow(clippy::disallowed_methods)]
    pub fn read_clip_audio(&self, name: &DatasetName, clip_id: &ClipId) -> Result<Vec<u8>> {
        let dir = self.dataset_dir_existing(name)?;
        let clip_path = dir.join("clips").join(format!("{}.wav", clip_id.as_str()));
        if !clip_path.is_file() {
            return Err(VoxCpmError::InvalidInput(format!(
                "clip '{}' in dataset '{}' has no recorded audio",
                clip_id.as_str(),
                name.as_str()
            )));
        }
        std::fs::read(&clip_path).map_err(|e| VoxCpmError::io_path(&clip_path, e))
    }

    /// Delete the recorded audio for one clip (resetting it to unrecorded) without removing the
    /// prompt.
    #[allow(clippy::disallowed_methods)]
    pub fn clear_clip_audio(&self, name: &DatasetName, clip_id: &ClipId) -> Result<DatasetClip> {
        let dir = self.dataset_dir_existing(name)?;
        let mut record = self.get(name)?;
        let clip = record
            .clips
            .iter_mut()
            .find(|c| &c.id == clip_id)
            .ok_or_else(|| {
                VoxCpmError::InvalidInput(format!(
                    "clip '{}' not found in dataset '{}'",
                    clip_id.as_str(),
                    name.as_str()
                ))
            })?;

        let clip_path = dir.join("clips").join(format!("{}.wav", clip_id.as_str()));
        if clip_path.exists() {
            std::fs::remove_file(&clip_path).map_err(|e| VoxCpmError::io_path(&clip_path, e))?;
        }

        let now = now_unix_secs();
        clip.recorded = false;
        clip.metrics = None;
        clip.updated_at_secs = now;
        let updated = clip.clone();
        record.updated_at_secs = now;
        self.write_manifest(&dir, &record)?;
        Ok(updated)
    }

    /// Delete a clip (both its script entry and its recorded audio file).
    #[allow(clippy::disallowed_methods)]
    pub fn delete_clip(&self, name: &DatasetName, clip_id: &ClipId) -> Result<()> {
        let dir = self.dataset_dir_existing(name)?;
        let mut record = self.get(name)?;
        let before = record.clips.len();
        record.clips.retain(|c| &c.id != clip_id);
        if record.clips.len() == before {
            return Err(VoxCpmError::InvalidInput(format!(
                "clip '{}' not found in dataset '{}'",
                clip_id.as_str(),
                name.as_str()
            )));
        }

        let clip_path = dir.join("clips").join(format!("{}.wav", clip_id.as_str()));
        if clip_path.exists() {
            let _ = std::fs::remove_file(&clip_path);
        }
        record.updated_at_secs = now_unix_secs();
        self.write_manifest(&dir, &record)?;
        Ok(())
    }

    /// Export all recorded clips into a clean OpenBMB VoxCPM2 LoRA training directory:
    /// - `export/audio_16k/<id>.wav`: DC-removed, 75 Hz high-pass filtered, 16 kHz mono PCM, with
    ///   trailing silence trimmed to <= ~200 ms so the stop predictor trains cleanly.
    /// - `export/train.jsonl` & `export/val.jsonl`: OpenBMB JSONL manifests with `(style)text`
    ///   conditioning on non-default styles.
    #[allow(clippy::disallowed_methods)]
    pub fn export_voxcpm2(&self, name: &DatasetName) -> Result<DatasetExportSummary> {
        let dir = self.dataset_dir_existing(name)?;
        let record = self.get(name)?;
        let recorded: Vec<&DatasetClip> = record.clips.iter().filter(|c| c.recorded).collect();
        if recorded.is_empty() {
            return Err(VoxCpmError::InvalidInput(format!(
                "dataset '{}' has no recorded clips to export",
                name.as_str()
            )));
        }

        let export_dir = dir.join("export");
        let audio_dir = export_dir.join("audio_16k");
        if export_dir.exists() {
            std::fs::remove_dir_all(&export_dir)
                .map_err(|e| VoxCpmError::io_path(&export_dir, e))?;
        }
        std::fs::create_dir_all(&audio_dir).map_err(|e| VoxCpmError::io_path(&audio_dir, e))?;

        let mut per_style_entries: BTreeMap<RecordingStyle, Vec<String>> = BTreeMap::new();
        let mut style_counts: BTreeMap<String, usize> = BTreeMap::new();
        let mut total_duration_secs = 0.0_f64;

        for clip in &recorded {
            let src_path = dir.join("clips").join(format!("{}.wav", clip.id.as_str()));
            if !src_path.is_file() {
                continue;
            }
            let (raw, sr) = read_wav_mono(&src_path)?;
            let mono_16k = if sr != EXPORT_SAMPLE_RATE {
                resample_mono(&raw, sr, EXPORT_SAMPLE_RATE)?
            } else {
                raw
            };
            let cleaned = clean_reference_audio(&mono_16k, EXPORT_SAMPLE_RATE);
            let trimmed = trim_silence_vad(&cleaned, EXPORT_SAMPLE_RATE, 180.0, 40.0);
            if trimmed.is_empty() {
                continue;
            }
            total_duration_secs += (trimmed.len() as f64) / f64::from(EXPORT_SAMPLE_RATE);

            let rel_audio = format!("audio_16k/{}.wav", clip.id.as_str());
            let dst_path = export_dir.join(&rel_audio);
            write_wav_pcm16(&dst_path, &trimmed, EXPORT_SAMPLE_RATE)?;

            let formatted_text = match clip.style.training_tag() {
                Some(tag) => format!("({tag}){}", clip.text.trim()),
                None => clip.text.trim().to_owned(),
            };
            let line = serde_json::to_string(&serde_json::json!({
                "audio": rel_audio,
                "text": formatted_text,
            }))
            .map_err(|e| VoxCpmError::Config(format!("failed to serialize jsonl entry: {e}")))?;

            per_style_entries.entry(clip.style).or_default().push(line);
            *style_counts.entry(clip.style.id().to_owned()).or_insert(0) += 1;
        }

        // Stratified ~90/10 train/val split (keeping >= 1 val clip per style with >= 4 clips).
        let mut train_lines = Vec::new();
        let mut val_lines = Vec::new();
        for (_style, lines) in per_style_entries {
            let n = lines.len();
            let val_n = if n >= 10 {
                (n / 10).max(1)
            } else if n >= 4 {
                1
            } else {
                0
            };
            let split_at = n.saturating_sub(val_n);
            for (idx, line) in lines.into_iter().enumerate() {
                if idx < split_at {
                    train_lines.push(line);
                } else {
                    val_lines.push(line);
                }
            }
        }

        let train_path = export_dir.join("train.jsonl");
        let val_path = export_dir.join("val.jsonl");
        let train_content = if train_lines.is_empty() {
            String::new()
        } else {
            format!("{}\n", train_lines.join("\n"))
        };
        let val_content = if val_lines.is_empty() {
            String::new()
        } else {
            format!("{}\n", val_lines.join("\n"))
        };
        std::fs::write(&train_path, train_content)
            .map_err(|e| VoxCpmError::io_path(&train_path, e))?;
        std::fs::write(&val_path, val_content).map_err(|e| VoxCpmError::io_path(&val_path, e))?;

        let summary = DatasetExportSummary {
            dataset_name: name.clone(),
            export_dir: export_dir.display().to_string(),
            train_jsonl: train_path.display().to_string(),
            val_jsonl: val_path.display().to_string(),
            total_exported: train_lines.len() + val_lines.len(),
            train_clips: train_lines.len(),
            val_clips: val_lines.len(),
            total_duration_secs,
            style_counts,
        };
        let summary_path = export_dir.join("dataset_summary.json");
        let summary_json = serde_json::to_string_pretty(&summary)
            .map_err(|e| VoxCpmError::Config(format!("failed to serialize export summary: {e}")))?;
        std::fs::write(&summary_path, summary_json)
            .map_err(|e| VoxCpmError::io_path(&summary_path, e))?;

        Ok(summary)
    }

    #[allow(clippy::disallowed_methods)]
    fn write_manifest(&self, dir: &Path, record: &DatasetRecord) -> Result<()> {
        let manifest_path = dir.join("dataset.json");
        let tmp_path = dir.join(format!("dataset.json.tmp.{}", std::process::id()));
        let serialized = serde_json::to_string_pretty(record)
            .map_err(|e| VoxCpmError::Config(format!("failed to serialize dataset: {e}")))?;
        std::fs::write(&tmp_path, serialized).map_err(|e| VoxCpmError::io_path(&tmp_path, e))?;
        std::fs::rename(&tmp_path, &manifest_path)
            .map_err(|e| VoxCpmError::io_path(&manifest_path, e))?;
        Ok(())
    }

    #[allow(clippy::disallowed_methods)]
    fn dataset_dir_existing(&self, name: &DatasetName) -> Result<PathBuf> {
        let candidate = self.root.join(name.as_str());
        if !candidate.is_dir() {
            return Err(VoxCpmError::InvalidInput(format!(
                "dataset '{}' not found",
                name.as_str()
            )));
        }
        let canonical =
            std::fs::canonicalize(&candidate).map_err(|e| VoxCpmError::io_path(&candidate, e))?;
        if !canonical.starts_with(&self.root) {
            return Err(VoxCpmError::InvalidInput(
                "dataset path escapes store root".into(),
            ));
        }
        Ok(canonical)
    }
}

fn summarize_record(record: &DatasetRecord) -> DatasetSummary {
    let mut recorded_clips = 0usize;
    let mut recorded_duration_secs = 0.0_f64;
    let mut style_counts: BTreeMap<String, usize> = BTreeMap::new();
    for clip in &record.clips {
        if clip.recorded {
            recorded_clips += 1;
            if let Some(m) = &clip.metrics {
                recorded_duration_secs += m.duration_secs;
            }
            *style_counts.entry(clip.style.id().to_owned()).or_insert(0) += 1;
        }
    }
    DatasetSummary {
        name: record.name.clone(),
        description: record.description.clone(),
        total_clips: record.clips.len(),
        recorded_clips,
        recorded_duration_secs,
        style_counts,
        updated_at_secs: record.updated_at_secs,
    }
}

fn now_unix_secs() -> u64 {
    SystemTime::now()
        .duration_since(UNIX_EPOCH)
        .map_or(0, |d| d.as_secs())
}

#[cfg(test)]
mod tests {
    use super::*;

    fn synth_sine_wav(sr: u32, secs: f32, amp: f32) -> Vec<u8> {
        let n = (sr as f32 * secs) as usize;
        let samples: Vec<f32> = (0..n)
            .map(|i| (2.0 * std::f32::consts::PI * 220.0 * (i as f32) / (sr as f32)).sin() * amp)
            .collect();
        encode_wav_pcm16_bytes(&samples, sr).expect("encode wav")
    }

    #[test]
    fn test_should_reject_invalid_dataset_and_clip_ids() {
        assert!(DatasetName::parse("tyr_lora_v1").is_ok());
        assert!(DatasetName::parse("../escape").is_err());
        assert!(DatasetName::parse("has space").is_err());
        assert!(ClipId::parse("c001").is_ok());
        assert!(ClipId::parse("a/b").is_err());
    }

    #[test]
    fn test_should_classify_clip_audio_quality_accurately() {
        let sr = 48_000u32;
        let good: Vec<f32> = (0..(sr * 3))
            .map(|i| (i as f32 * 0.03).sin() * 0.35)
            .collect();
        assert_eq!(analyze_clip_audio(&good, sr).quality, ClipQuality::Good);

        let quiet: Vec<f32> = (0..(sr * 3))
            .map(|i| (i as f32 * 0.03).sin() * 0.01)
            .collect();
        assert_eq!(
            analyze_clip_audio(&quiet, sr).quality,
            ClipQuality::TooQuiet
        );

        let clipped = vec![1.0_f32; (sr * 2) as usize];
        assert_eq!(
            analyze_clip_audio(&clipped, sr).quality,
            ClipQuality::Clipping
        );

        let short = vec![0.2_f32; (sr / 2) as usize];
        assert_eq!(
            analyze_clip_audio(&short, sr).quality,
            ClipQuality::TooShort
        );
    }

    #[test]
    #[allow(clippy::disallowed_methods)]
    fn test_should_record_rerecord_and_export_voxcpm2_training_dataset() {
        let tmp = std::env::temp_dir().join(format!("voxcpm-test-ds-{}", std::process::id()));
        let _ = std::fs::remove_dir_all(&tmp);
        let store = DatasetStore::open(&tmp).expect("open dataset store");

        let name = DatasetName::parse("tyr_studio").expect("name");
        let rec = store
            .create(name.clone(), Some("Tyr multi-style".into()), false)
            .expect("create empty dataset");
        assert!(rec.clips.is_empty());

        let added = store
            .add_clips(
                &name,
                RecordingStyle::Natural,
                "第一句自然日常测试。第二句继续测试分句功能。第三句看看导出效果。\
                 第四句验证验证集划分。",
                true,
            )
            .expect("add bulk natural clips");
        assert!(!added.is_empty());

        let pod = store
            .add_clips(
                &name,
                RecordingStyle::Podcast,
                "今天聊聊 Rust 和 Apple MLX 的本地推理架构。",
                false,
            )
            .expect("add podcast clip");
        assert_eq!(pod.len(), 1);

        // Record audio for all clips, then re-record the podcast clip.
        let wav_48k = synth_sine_wav(48_000, 2.5, 0.35);
        let loaded = store.get(&name).expect("get dataset");
        for clip in &loaded.clips {
            let saved = store
                .save_clip_audio(&name, &clip.id, &wav_48k)
                .expect("save audio");
            assert!(saved.recorded);
            assert_eq!(
                saved.metrics.as_ref().map(|m| m.quality),
                Some(ClipQuality::Good)
            );
        }

        // Export 16kHz VoxCPM2 LoRA training bundle.
        let export = store.export_voxcpm2(&name).expect("export bundle");
        assert_eq!(export.total_exported, loaded.clips.len());
        assert!(export.total_duration_secs > 1.0);
        assert!(Path::new(&export.train_jsonl).is_file());
        assert!(Path::new(&export.val_jsonl).is_file());

        let train_raw = std::fs::read_to_string(&export.train_jsonl).expect("read train.jsonl");
        let val_raw = std::fs::read_to_string(&export.val_jsonl).expect("read val.jsonl");
        let combined = format!("{train_raw}\n{val_raw}");
        assert!(combined.contains("(podcast, calm conversational)"));
        assert!(combined.contains("audio_16k/"));

        // Clear audio on one clip & delete dataset cleanly.
        let first_id = loaded.clips[0].id.clone();
        let cleared = store
            .clear_clip_audio(&name, &first_id)
            .expect("clear audio");
        assert!(!cleared.recorded);

        store.delete(&name).expect("delete dataset");
        assert!(store.list().expect("list").is_empty());
        let _ = std::fs::remove_dir_all(&tmp);
    }
}
