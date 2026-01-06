# AI播客生成系统

基于Hunyuan-7B-Instruct微调的智能播客对话生成系统，支持主题生成和文档RAG检索，可生成高质量的中文播客对话内容并合成音频。

## 演示视频
https://www.bilibili.com/video/BV1V9kXBLEw6/

## 写在前面
备注：
由于资源包限制，本人自费购入额外的一个超自然
大模型语音，但仍然不够覆盖所有的内容
故建议评委老师能多听一点
选做部分的音频，因为这个部分全部都是
超自然大模型音色生成的，
效果会好很多。

## 2025-11-15 描述更新：
按照比赛要求，所有需要测评的Excel表格内容已完成，表格链接：https://docs.qq.com/sheet/DRkdzWkR1aXp6UGRH?tab=000001

**说明：** 由于腾讯云的超自然大模型音色额度已经用完，所以部分评测的mp3只能使用大模型音色或者通用音色，质量是会有下降的，但是文本的播客质量不会有任何影响，因为都是基于微调后的本地部署的模型跑的，这一点希望评委老师能谅解，谢谢。

## 功能特点

- **双模式生成**：支持纯主题生成和基于文档的RAG增强生成
- **结构化输出**：3段式播客结构，主持人与嘉宾深度对话
- **文档理解**：支持PDF、PPTX、DOCX、MD、TXT等多种格式
- **TTS合成**：集成腾讯云TTS，一键生成播客音频
- **高质量输出**：平均2200+字的深度内容

---

## 快速开始

### 环境准备

```bash
#拉取代码
git clone git@atomgit.com:tencent-hunyuan-ai-podcast/bbee55f065069b5852002997a10dfd3c.git

# 创建conda环境
cd tencent-hunyuan-ai-podcast
conda create -n broadcast python=3.10 -y
conda activate broadcast

# 安装依赖
pip install -r requirements.txt

# 模型下载
### 1. 下载基础模型
pip install huggingface-hub
huggingface-cli download Tencent/Hunyuan-7B-Instruct \
      --local-dir models/Hunyuan-7B-Instruct \
      --local-dir-use-symlinks False \
      --token hf_*****(配置自己的huggingface token)
      
### 2. 下载 LoRA 权重
huggingface-cli download xiaodouzi666/hunyuan-podcast-lora \
      --local-dir train/output/hunyuan_lora \
      --local-dir-use-symlinks False \
      --token hf_*****(配置自己的huggingface token)

### 3. 验证安装
python generate_podcast.py "人工智能的未来"     



# RAG功能额外依赖（可选）
pip install faiss-cpu sentence-transformers pymupdf python-pptx python-docx jieba
```

### 确认模型文件

```
models/Hunyuan-7B-Instruct/     # 基础模型
train/output/hunyuan_lora/       # LoRA权重
```

---

## 使用方法

### 方法一：基础生成（generate_podcast.py）

适用于纯主题生成，不需要参考文档。

```bash
# 基本用法
python generate_podcast.py "你的播客主题"

# 示例
python generate_podcast.py "人工智能在医疗诊断中的应用"
python generate_podcast.py "区块链技术的未来发展"
python generate_podcast.py "元宇宙的商业前景"
```

**输出文件**：`out/podcast_<主题>.json`

**特点**：
- 快速生成，无需额外文档
- 基于模型知识创作内容
- 适合通用主题讨论

### 方法二：RAG增强生成（podcast_gen_rag.py）

支持文档检索，基于提供的资料生成更准确的播客内容。

#### 1. 仅主题生成
```bash
python podcast_gen_rag.py --topic "人工智能的未来"
```

#### 2. 仅文档生成（自动理解文档内容）
```bash
python podcast_gen_rag.py --files paper.pdf slides.pptx notes.md
```

#### 3. 主题+文档（推荐）
```bash
python podcast_gen_rag.py \
    --topic "AI在医疗领域的应用" \
    --files research.pdf data.docx slides.pptx
```

#### 4. 生成并合成音频
```bash
python podcast_gen_rag.py \
    --topic "大模型技术发展" \
    --files llm_paper.pdf \
    --audio
```

#### 5. 指定输出路径
```bash
python podcast_gen_rag.py \
    --topic "量子计算" \
    --files quantum.pdf \
    --out out/quantum_podcast.json \
    --audio
```

**参数说明**：
- `--topic`：播客主题（可选）
- `--files`：输入文档，支持多个文件
- `--audio`：自动生成TTS音频
- `--out`：指定输出路径
- `--index-dir`：FAISS索引缓存目录
- `--rebuild`：强制重建文档索引
- `--skip-rag`：跳过文档检索，仅用主题

**输出文件**：
- JSON：`out/podcast_<主题或标题>.json`
- 音频：`tts/audio/<播客标题>.mp3`

**特点**：
- 基于文档内容生成，更准确
- 自动提取文档要点
- 支持多文档融合
- 避免信息杜撰


### **新增：** 新增Web功能使用说明
核心功能

  podcast_gen_rag_web.py 在原版基础上新增了URL网页抓取功能，支持：
  - 微信公众号文章
  - 普通网页（新闻、博客等）
  - 与本地文件（PDF/DOCX/TXT）混合使用

  ---
  基础用法

  1. 单个URL生成播客

  python podcast_gen_rag_web.py \
    --files "https://mp.weixin.qq.com/s/xxx" \
    --out output.json

  说明：
  - 自动抓取URL内容
  - 使用RAG检索关键信息
  - 生成≥2200字播客JSON

  ---
  2. URL + 自定义主题

  python podcast_gen_rag_web.py \
    --files "https://news.qq.com/xxx" \
    --topic "深度解读这篇新闻背后的商业逻辑" \
    --out output.json

  说明：
  - 指定主题可以让播客更聚焦
  - RAG会根据主题检索最相关片段

  ---
  3. 多个URL混合

  python podcast_gen_rag_web.py \
    --files "https://mp.weixin.qq.com/s/aaa" \
            "https://www.163.com/dy/article/bbb" \
            "https://www.sohu.com/a/ccc" \
    --out output.json

  说明：
  - 支持多个URL
  - 所有内容会合并后建立统一索引
  - 播客会综合多篇文章内容

  ---
  4. URL + 本地文件混合

  python podcast_gen_rag_web.py \
    --files "research.pdf" \
            "https://mp.weixin.qq.com/s/xxx" \
            "notes.txt" \
    --topic "AI行业最新趋势" \
    --out output.json

  说明：
  - 本地文件和URL可以混用
  - 自动识别URL（以http开头）
  - RAG统一索引所有来源

  ---
  网页抓取特性

  支持的网站类型

  1. 微信公众号 - 自动识别 js_content 结构
  2. 新闻网站 - 自动提取 <article> 标签
  3. 通用网页 - 提取主体段落内容

  抓取流程

  URL → 发送HTTP请求 → BeautifulSoup解析 → 提取正文
    → 分块（700字/块） → FAISS索引 → 检索6个相关块
    → LLM提炼12条要点 → 生成播客

  User-Agent

  使用Chrome浏览器UA，绕过基础反爬虫：
  Mozilla/5.0 (Windows NT 10.0; Win64; x64) AppleWebKit/537.36

  ---
  高级选项

  强制重建索引

  python podcast_gen_rag_web.py \
    --files "https://xxx" \
    --rebuild \
    --out output.json

  说明： 删除旧索引，重新抓取和建立索引

  指定索引目录

  python podcast_gen_rag_web.py \
    --files "https://xxx" \
    --index-dir my_index \
    --out output.json

  说明： 使用独立索引目录，避免混淆

  生成音频

  python podcast_gen_rag_web.py \
    --files "https://xxx" \
    --audio \
    --out output.json

  说明： 同时生成JSON和MP3音频（需配置TTS）
---

## TTS音频合成

### 配置腾讯云密钥

```bash
# 方法1：环境变量
export TENCENTCLOUD_SECRET_ID="你的SecretId"
export TENCENTCLOUD_SECRET_KEY="你的SecretKey"

# 方法2：配置文件 tts/config.json
{
  "SECRET_ID": "你的SecretId",
  "SECRET_KEY": "你的SecretKey"
}
```

### 手动合成音频

```bash
# 从已有JSON生成音频
python tts/tts_synthesis.py out/你的播客.json
```

**音色配置**：
- 主持人（女）：专业梓欣 (602005)
- 嘉宾（男）：知心大林 (603005)
- 语速：标准1.0x
- 采样率：24kHz

---

## 输出格式

### JSON结构

```json
{
  "podcastTitle": "播客节目名",
  "episodeTitle": "本期主题",
  "host": "主持人姓名",
  "guests": ["嘉宾姓名"],
  "topic_summary": "内容概述",
  "segments": [
    {
      "segmentIndex": 1,
      "segmentTitle": "第一幕：标题",
      "summary": "段落概述",
      "transcript": [
        {"speaker": "host", "line": "对话内容"},
        {"speaker": "guest", "line": "对话内容"}
      ]
    }
  ]
}
```

---

## 模型训练（可选）

### 1. 准备训练数据

```bash
# 生成训练数据（需要API密钥）
export YOUR_API_KEY="your-api-key"
python gen_claude.py --limit 202

# 转换为训练格式
python prepare_training_data.py
```

### 2. 开始训练

```bash
python train_claude_lora.py 2>&1 | tee training.log
```

**训练配置**：
- 模型：Hunyuan-7B-Instruct
- 方法：LoRA (rank=16, alpha=32)
- 轮数：6 epochs
- 时长：~35分钟 (3090Ti)
- 显存：~23GB

### 3. 训练结果

- Final loss: 1.17
- Eval loss: 1.278
- 可训练参数：41.9M (0.56%)

---

## 项目结构

```
hunyuan-broadcast/
├── generate_podcast.py       # 基础播客生成
├── podcast_gen_rag.py        # RAG增强版生成
├── prepare_training_data.py  # 数据预处理
├── train_claude_lora.py      # LoRA训练脚本
├── gen_claude.py             # 训练数据生成
├── tts/
│   └── tts_synthesis.py     # TTS音频合成
├── train/output/
│   └── hunyuan_lora/         # LoRA权重文件
├── data/                     # 训练数据
├── out/                      # 生成的JSON文件
└── rag_index/                # FAISS索引缓存
```

---

## 常见问题

### 1. 生成的内容太短？
- 检查max_new_tokens参数，建议设置为4000
- 确保prompt中明确要求2200+字

### 2. RAG检索效果不好？
- 尝试调整chunk_size（默认700字）
- 增加retrieve_k参数获取更多相关片段
- 使用--rebuild强制重建索引

### 3. TTS合成失败？
- 检查腾讯云密钥配置
- 确认有足够的TTS资源包配额
- 验证音色ID是否正确（603xxx系列）

### 4. 内存不足？
- 使用量化版本模型
- 减少batch size
- 使用CPU offloading

---

## 效果示例

**生成主题**："人工智能的未来发展"
- 字数：3752字
- 时长：6分钟音频
- 结构：3段完整对话
- 质量：包含具体数据、案例和深度讨论

---





