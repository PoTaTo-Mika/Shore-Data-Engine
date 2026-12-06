# Shore-Data-Engine ↔ Hanabi-TTS 数据流转规约（v1.0）

本文档定义数据仓库（`Shore-Data-Engine`）向训练仓库（`Hanabi-TTS`）交付的标准分片格式、JSONL 标注规约与可选的 Qwen3-TTS 12.5Hz Codec 缓存规约。

设计原则：
- **隔离运行态与交付态**：`Shore-Data-Engine` 运行期继续使用 append-only 的 `stageN` 键保障断点续传；交付给训练侧前通过 `python -m engine.export` 归并、校验并导出为本规约定义的语义化 JSONL。
- **同 stem 绑定，主键关联**：所有文件以 `<shard>` 同名配对，用 tar 成员路径 `name` 做唯一关联键，不依赖易碎的外部路径或行号偏移。
- **单句原子形态（Form A）**：每行对应一条单句音频；多轮与对话能力在训练构建阶段通过 `speaker` 分组与 `<|speaker:N|>` 标签及词级时间戳交错切分派生。
- **整数毫秒时间基准**：与 Qwen3-TTS Codec（`24 kHz` / `12.5 Hz` / `80 ms/frame`）及 `400 ms`（`5 frames`）流式时间窗精确整除，杜绝浮点换算漂移。

---

## 1. 分片文件组织

每个数据分片 `<shard>` 位于同一目录，包含以下 2~3 个同前缀文件：

| 文件 | 必选 | 角色 |
| --- | --- | --- |
| `<shard>.tar` | 是 | 清洗切分后的音频真源（`.opus` / `.wav` 等），成员名即 `name` |
| `<shard>.jsonl` | 是 | 本规约定义的标准标注（UTF-8，每行一条完整记录） |
| `<shard>.codec.parquet` | 否 | 预抽取的 Qwen3-TTS 12.5Hz Codec 缓存；缺失时训练侧直接读取 `<shard>.tar` 实时编码 |

---

## 2. 标准 JSONL 记录格式（v1.0）

每行一条独立 JSON 对象，对应 `<shard>.tar` 中的一个音频成员：

```json
{
  "version": "1.0",
  "name": "ep01_003.opus",
  "duration_ms": 4240,
  "language": "zh",
  "text": "甚至出现交易几乎停滞的情况。",
  "speaker": "ep01#spk_0",
  "words": [
    {"text": "甚至", "start_ms": 160, "end_ms": 480, "conf": 0.96},
    {"text": "出现", "start_ms": 480, "end_ms": 800, "conf": 0.94}
  ],
  "align": {
    "model": "Qwen3-ForcedAligner-0.6B",
    "conf_mean": 0.95,
    "conf_min": 0.88,
    "repaired": 0
  },
  "meta": {
    "source": "bilibili",
    "asr_model": "Qwen3-ASR-1.7B",
    "multi_spk": false,
    "sing": false,
    "quality": {"dnsmos": 3.4},
    "instruct": null,
    "voice_desc": null,
    "rich_text": null
  }
}
```

### 字段规约

| 字段 | 类型 | 必填 | 约束与说明 |
| --- | --- | --- | --- |
| `version` | `string` | 是 | 规约版本号，当前固定 `"1.0"` |
| `name` | `string` | 是 | 分片内唯一，与 `<shard>.tar` 音频成员路径及 `<shard>.codec.parquet` 的 `name` 列完全一致 |
| `duration_ms` | `integer` | 是 | 音频精确时长（毫秒），必须 `> 0` |
| `language` | `string \| null` | 否 | 规范短语言标签（如 `"zh"`, `"en"`, `"zh:yue"`, `"ja"`） |
| `text` | `string` | 是 | 保留完整原始标点的转写文本，UTF-8 NFC，去首尾空白且非空 |
| `phonemes` | `string` | 否 | 可选全局 IPA 音素字符串（由 `stage2` 的 `phoneme` 配置开启生成，保留标点）；未开启时省略该键以控制数据体积 |
| `speaker` | `string \| null` | 否 | 说话人标识（建议 `<group>#<spk_id>`）；为空时仅参与标准 TTS，不参与 few-shot / multi-speaker 配对 |
| `words` | `list[Word] \| null` | 否 | 词/字级强制对齐结果；构造流式/双工交错样本时必填，缺省为 `null` 时仅参与整句 TTS |
| `align` | `AlignInfo \| null` | 否 | 对齐置信度汇总：`model`, `conf_mean`, `conf_min`, `repaired` |
| `meta` | `object` | 否 | 扩展元信息收口容器（`source`, `asr_model`, `multi_spk`, `sing`, `quality`, `instruct`, `voice_desc`, `rich_text` 等）；下游应忽略未知键 |

#### `Word` 结构
- `text` (`string`): 词或字符文本，非空
- `start_ms` (`integer`): 起始时间（ms），满足 `0 <= start_ms <= end_ms <= duration_ms`
- `end_ms` (`integer`): 结束时间（ms），且相邻词按 `start_ms` 单调不减
- `conf` (`float`): 置信度，范围 `[0.0, 1.0]`

#### 标点与时间戳对齐约定
`Qwen3-ForcedAligner` 输出的 `words` 不包含标点符号，而 `text` 保留原始标点：
- 数据侧不篡改 `words`，原样保留 aligner 词序列与带标点的 `text`；
- 训练构建侧按顺序将 `words` 匹配回 `text` 的字符区间：**紧随 `word[i]` 之后的尾随标点继承 `word[i].end_ms`，句首前导标点继承 `word[0].start_ms`**，从而在按 `400 ms`（5 帧）切分流式文本块时同时保留标点语气与文本守恒（拼接全部文本块等于原始 `text`）。

---

## 3. 伴生 Codec 缓存规约（`<shard>.codec.parquet`）

目标 Codec 为 **Qwen3-TTS-Tokenizer-12Hz**（`24 kHz` 输入，`12.5 Hz` / `80 ms` 每帧，`16` 个码本，每个码本 `2048` 项）。

### 表结构（Arrow Schema）

| 列名 | Arrow 类型 | 说明 |
| --- | --- | --- |
| `name` | `string` | 与 `<shard>.jsonl` 及 `<shard>.tar` 完全一致的主键 |
| `frames` | `int32` | Codec 总帧数，应满足 `abs(frames * 80 - duration_ms) <= 240` |
| `tokens` | `binary` | 小端无符号 16 位整数（`<u2`），**frame-major** 排布 `(frames, num_codebooks)` |

### Schema Metadata（必填，加载时强校验）

```text
codec_id      = "Qwen3-TTS-Tokenizer-12Hz"
sample_rate   = "24000"
frame_rate    = "12.5"
frame_ms      = "80"
num_codebooks = "16"
codebook_size = "2048"
layout        = "frame_major"
audio_norm    = "raw" | "apbwe+lufs-23"
```

---

## 4. 导出命令（Shore-Data-Engine）

在 `Shore-Data-Engine` 运行完 `engine.run`（preprocess + ASR + ForcedAligner）后，执行：

```bash
python -m engine.export --config engine/configs/run.yaml --output exported_shards
```

导出器会按配置将每个 `<shard>.tar` 与其运行期 `<shard>.jsonl` 归并为标准 v1.0 `<shard>.jsonl`（可选软链 `<shard>.tar`），并在输出根目录写入包含实际观测模型列表与流水线配置的 `config.yaml` 以便排查模型来源；随后交由 `Hanabi-TTS` 的 `hanabi_tts.datasets.build.build_parquet` 构建训练 Parquet。
