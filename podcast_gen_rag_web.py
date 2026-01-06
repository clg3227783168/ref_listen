#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
主题 + 文件/URL → RAG(FAISS+bge-zh) → 事实要点 → 播客 JSON → TTS音频
支持PDF、PPTX、DOCX、MD、TXT文件 + 网页/公众号URL的内容检索和播客生成
"""

import os
import sys
import io
import re
import json
import time
import argparse
import uuid
import hashlib
from typing import List, Tuple, Dict, Any
from dataclasses import dataclass

import numpy as np
import torch
from transformers import AutoTokenizer, AutoModelForCausalLM
from peft import PeftModel

# URL抓取依赖
try:
    import requests
    from bs4 import BeautifulSoup
except ImportError:
    requests = None
    BeautifulSoup = None

# ===== 模型路径配置 =====
MODEL_PATH = "models/Hunyuan-7B-Instruct"
LORA_PATH = "train/output/hunyuan_lora"

# ===== 生成控制参数 =====
TARGET_LEN = 2200          # 软约束：≥ 2200 字
TEMPERATURE = 0.7
TOP_P = 0.9
MAX_NEW_TOKENS = 4000

# ===== RAG/分块参数 =====
EMB_MODEL = "BAAI/bge-base-zh-v1.5"
CHUNK_CHARS = 700          # 检索分块大小（中文字符）
CHUNK_OVERLAP = 80
RETRIEVE_K = 10            # 先取TopK
MMR_K = 6                  # MMR最终保留
MAX_FACTS = 12             # facts_bullets条数上限

# ===== 文件解析依赖 =====
try:
    import fitz  # PyMuPDF
except Exception:
    fitz = None

try:
    from pptx import Presentation
except Exception:
    Presentation = None

try:
    import docx
except Exception:
    docx = None

try:
    from pdfminer.high_level import extract_text as pdfminer_extract_text
except Exception:
    pdfminer_extract_text = None

try:
    import markdown2
except Exception:
    markdown2 = None

import jieba
import faiss
from sentence_transformers import SentenceTransformer

# ------------------ 工具函数 ------------------
def clean_text(s: str) -> str:
    """清理文本中的特殊字符"""
    s = s.replace("\u3000", " ").replace("\xa0", " ")
    s = re.sub(r"[ \t]+", " ", s)
    s = re.sub(r"\n{3,}", "\n\n", s)
    return s.strip()

def file_sha1(path: str) -> str:
    """计算文件SHA1哈希"""
    h = hashlib.sha1()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1<<20), b""):
            h.update(chunk)
    return h.hexdigest()

def split_cn_for_gen(text: str, limit: int = 150):
    """生成/合成时的短句切分（用于TTS）"""
    sents = re.split(r"(?<=[。！？；!?])", text)
    out, buf = [], ""
    for s in sents:
        if len(buf) + len(s) <= limit:
            buf += s
        else:
            if buf: out.append(buf)
            buf = s
    if buf: out.append(buf)
    return [x.strip() for x in out if x.strip()]

def is_url(path: str) -> bool:
    """判断输入是否为URL"""
    return path.startswith("http://") or path.startswith("https://")

def extract_from_url(url: str) -> str:
    """从URL抓取网页内容"""
    if requests is None or BeautifulSoup is None:
        raise RuntimeError("需要安装 requests 和 beautifulsoup4: pip install requests beautifulsoup4")

    print(f"  抓取URL: {url}")

    try:
        headers = {
            'User-Agent': 'Mozilla/5.0 (Windows NT 10.0; Win64; x64) AppleWebKit/537.36 (KHTML, like Gecko) Chrome/91.0.4472.124 Safari/537.36'
        }
        response = requests.get(url, headers=headers, timeout=30)
        response.encoding = response.apparent_encoding

        if response.status_code != 200:
            raise RuntimeError(f"HTTP错误: {response.status_code}")

        soup = BeautifulSoup(response.text, 'html.parser')

        # 移除脚本和样式
        for script in soup(["script", "style", "nav", "footer", "header"]):
            script.decompose()

        # 尝试多种方式提取正文
        # 1. 微信公众号特定结构
        content_div = soup.find('div', {'id': 'js_content'})
        if content_div:
            text = content_div.get_text(separator='\n', strip=True)
            print(f"  ✓ 提取公众号文章 ({len(text)} 字符)")
            return text

        # 2. 尝试 article 标签
        article = soup.find('article')
        if article:
            text = article.get_text(separator='\n', strip=True)
            print(f"  ✓ 提取文章内容 ({len(text)} 字符)")
            return text

        # 3. 尝试找最大的 div
        main_content = soup.find('div', class_=re.compile(r'content|article|main|post|body', re.I))
        if main_content:
            text = main_content.get_text(separator='\n', strip=True)
            print(f"  ✓ 提取主体内容 ({len(text)} 字符)")
            return text

        # 4. 回退：提取所有文本
        text = soup.get_text(separator='\n', strip=True)
        print(f"  ⚠ 提取全部文本 ({len(text)} 字符)")
        return text

    except Exception as e:
        raise RuntimeError(f"URL抓取失败: {str(e)}")

# ------------------ 文本分块 ------------------
def chunk_text(text: str, chunk_chars=CHUNK_CHARS, overlap=CHUNK_OVERLAP) -> List[str]:
    """将文本分割成重叠的块"""
    sents = re.split(r"(?<=[。！？；!?])", text)
    sents = [s.strip() for s in sents if s.strip()]
    chunks, buf = [], ""
    for s in sents:
        if len(buf) + len(s) <= chunk_chars:
            buf += s
        else:
            if buf: chunks.append(buf)
            # overlap：保留buf尾部一段作为下一块的头
            tail = buf[-overlap:] if overlap > 0 else ""
            buf = (tail + s)[:chunk_chars]
    if buf: chunks.append(buf)
    return chunks

# ------------------ 文件解析 ------------------
def extract_from_pdf(path: str) -> str:
    """从PDF文件提取文本"""
    if fitz is not None:
        doc = fitz.open(path)
        texts = []
        for page in doc:
            texts.append(page.get_text("text"))
        return "\n".join(texts)
    elif pdfminer_extract_text is not None:
        return pdfminer_extract_text(path)
    else:
        raise RuntimeError("缺少 PDF 解析依赖：请安装 PyMuPDF 或 pdfminer.six")

def extract_from_pptx(path: str) -> str:
    """从PPTX文件提取文本"""
    if Presentation is None:
        raise RuntimeError("缺少 PPTX 解析依赖：pip install python-pptx")
    prs = Presentation(path)
    out = []
    for i, slide in enumerate(prs.slides):
        buf = []
        for shape in slide.shapes:
            if hasattr(shape, "text") and shape.text:
                buf.append(shape.text)
        if buf:
            out.append(f"[Slide {i+1}]\n" + "\n".join(buf))
    return "\n\n".join(out)

def extract_from_docx(path: str) -> str:
    """从DOCX文件提取文本"""
    if docx is None:
        raise RuntimeError("缺少 DOCX 解析依赖：pip install python-docx")
    d = docx.Document(path)
    return "\n".join([p.text for p in d.paragraphs if p.text.strip()])

def extract_from_md(path: str) -> str:
    """从Markdown文件提取文本"""
    if markdown2 is None:
        with open(path, "r", encoding="utf-8", errors="ignore") as f:
            return f.read()
    with open(path, "r", encoding="utf-8", errors="ignore") as f:
        md = f.read()
    html = markdown2.markdown(md)
    text = re.sub(r"<[^>]+>", "", html)
    return text

def extract_from_txt(path: str) -> str:
    """从文本文件提取内容"""
    with open(path, "r", encoding="utf-8", errors="ignore") as f:
        return f.read()

def extract_text_from_file(path: str) -> str:
    """根据文件扩展名提取文本"""
    ext = os.path.splitext(path)[1].lower()
    if ext == ".pdf":
        return extract_from_pdf(path)
    if ext in [".ppt", ".pptx"]:
        return extract_from_pptx(path)
    if ext == ".docx":
        return extract_from_docx(path)
    if ext == ".md":
        return extract_from_md(path)
    if ext in [".txt", ".log"]:
        return extract_from_txt(path)
    raise RuntimeError(f"不支持的文件类型: {ext}")

def extract_content(source: str) -> str:
    """统一入口：支持URL和本地文件"""
    if is_url(source):
        return extract_from_url(source)
    else:
        return extract_text_from_file(source)

# ------------------ 索引数据结构 ------------------
@dataclass
class Chunk:
    doc_id: str
    source: str
    chunk_id: int
    text: str

@dataclass
class IndexPack:
    index: Any
    dim: int
    chunks: List[Chunk]
    emb_model_name: str

# ------------------ 构建 / 读取 FAISS 索引 ------------------
def build_index(files: List[str], index_dir: str) -> IndexPack:
    """构建FAISS索引"""
    os.makedirs(index_dir, exist_ok=True)
    print(f"加载嵌入模型 {EMB_MODEL}...")
    emb_model = SentenceTransformer(EMB_MODEL, trust_remote_code=True)
    dim = emb_model.get_sentence_embedding_dimension()

    chunks: List[Chunk] = []
    meta = {"emb_model": EMB_MODEL, "files": []}

    for source in files:
        try:
            if is_url(source):
                print(f"解析URL: {source}")
                text = clean_text(extract_content(source))
                doc_id = hashlib.sha1(source.encode()).hexdigest()
                source_name = source[:50] + "..." if len(source) > 50 else source
            else:
                print(f"解析文件: {source}")
                text = clean_text(extract_content(source))
                doc_id = file_sha1(source)
                source_name = os.path.basename(source)

            if not text:
                print(f"  ✗ 无内容")
                continue

            meta["files"].append({"path": source, "id": doc_id})
            parts = chunk_text(text, CHUNK_CHARS, CHUNK_OVERLAP)
            print(f"  ✓ 提取了 {len(parts)} 个文本块")

            for i, p in enumerate(parts):
                chunks.append(Chunk(doc_id=doc_id, source=source_name, chunk_id=i, text=p))
        except Exception as e:
            print(f"  ✗ 解析失败: {e}")

    if not chunks:
        raise RuntimeError("没有可用文本用于索引")

    # 嵌入
    print(f"生成 {len(chunks)} 个文本块的向量...")
    batch = [c.text for c in chunks]
    embs = emb_model.encode(batch, batch_size=64, show_progress_bar=True, normalize_embeddings=True)
    embs = np.asarray(embs, dtype="float32")

    # 余弦相似：用内积 + 归一化
    index = faiss.IndexFlatIP(dim)
    index.add(embs)

    # 保存
    faiss.write_index(index, os.path.join(index_dir, "index.faiss"))
    with open(os.path.join(index_dir, "meta.json"), "w", encoding="utf-8") as f:
        json.dump({
            "dim": dim,
            "emb_model": EMB_MODEL,
            "chunks": [{"doc_id": c.doc_id, "source": c.source, "chunk_id": c.chunk_id, "text": c.text}
                       for c in chunks],
            "files": meta["files"]
        }, f, ensure_ascii=False, indent=2)

    return IndexPack(index=index, dim=dim, chunks=chunks, emb_model_name=EMB_MODEL)

def load_index(index_dir: str) -> IndexPack:
    """加载已存在的FAISS索引"""
    idx_path = os.path.join(index_dir, "index.faiss")
    meta_path = os.path.join(index_dir, "meta.json")
    if not (os.path.exists(idx_path) and os.path.exists(meta_path)):
        raise FileNotFoundError("索引文件不存在")
    index = faiss.read_index(idx_path)
    with open(meta_path, "r", encoding="utf-8") as f:
        meta = json.load(f)
    chunks = [Chunk(**c) for c in meta["chunks"]]
    return IndexPack(index=index, dim=meta["dim"], chunks=chunks, emb_model_name=meta["emb_model"])

def need_rebuild(index_dir: str, files: List[str]) -> bool:
    """检查是否需要重建索引"""
    meta_path = os.path.join(index_dir, "meta.json")
    if not os.path.exists(meta_path):
        return True
    with open(meta_path, "r", encoding="utf-8") as f:
        meta = json.load(f)
    known = {x.get("id", x.get("sha1", "")) for x in meta.get("files", [])}
    # 对URL和文件分别处理
    current = set()
    for p in files:
        if is_url(p):
            current.add(hashlib.sha1(p.encode()).hexdigest())
        else:
            current.add(file_sha1(p))
    return current != known or meta.get("emb_model") != EMB_MODEL

# ------------------ 检索（含 MMR 去重多样性） ------------------
def mmr(query_vec: np.ndarray, doc_vecs: np.ndarray, top_k: int, lambda_mult: float = 0.5):
    """最大边际相关性（MMR）算法，增加检索多样性"""
    picked = []
    # 初选与候选
    sims = (doc_vecs @ query_vec.reshape(-1, 1)).ravel()  # 内积=cos
    cand_idx = sims.argsort()[::-1].tolist()

    picked.append(cand_idx.pop(0))
    while len(picked) < top_k and cand_idx:
        max_score, max_idx = -1e9, None
        for idx in cand_idx:
            # 与已选的最大相似度
            div = max([doc_vecs[idx] @ doc_vecs[j] for j in picked])
            score = lambda_mult * sims[idx] - (1 - lambda_mult) * div
            if score > max_score:
                max_score, max_idx = score, idx
        picked.append(max_idx)
        cand_idx.remove(max_idx)
    return picked

def retrieve(index_pack: IndexPack, query: str, k: int = RETRIEVE_K, mmr_k: int = MMR_K) -> List[Chunk]:
    """检索相关文本块"""
    print(f"检索与'{query[:30]}...'相关的内容...")
    emb_model = SentenceTransformer(index_pack.emb_model_name, trust_remote_code=True)
    q = emb_model.encode([query], normalize_embeddings=True)
    D, I = index_pack.index.search(np.asarray(q, dtype="float32"), k)
    cand_idx = I[0]

    # 取候选嵌入做 MMR
    doc_vecs = index_pack.index.reconstruct_n(0, index_pack.index.ntotal)
    picked = mmr(q[0], doc_vecs[cand_idx], top_k=min(mmr_k, len(cand_idx)), lambda_mult=0.65)
    final_idx = [cand_idx[i] for i in picked]

    return [index_pack.chunks[i] for i in final_idx]

# ------------------ 加载LLM模型 ------------------
def load_model():
    """加载Hunyuan模型及LoRA权重"""
    print("加载模型...")
    tokenizer = AutoTokenizer.from_pretrained(
        MODEL_PATH, trust_remote_code=True, use_fast=False
    )
    base_model = AutoModelForCausalLM.from_pretrained(
        MODEL_PATH,
        trust_remote_code=True,
        torch_dtype=torch.bfloat16,
        device_map="auto"
    )
    model = PeftModel.from_pretrained(base_model, LORA_PATH)
    model = model.merge_and_unload()
    print("✓ 模型加载完成")
    return tokenizer, model

# ------------------ 从检索片段提炼事实要点 ------------------
def summarize_chunk(tokenizer, model, topic: str, chunk: str, max_bullets: int = 5) -> List[str]:
    """使用LLM从文本块提炼要点"""
    sys_prompt = (
        "你是严谨的研究助理。仅从给定材料中提炼关键事实要点，"
        "避免杜撰；每条不超过40字；简体中文条列输出。"
    )
    user_prompt = f"""主题：{topic}
材料：
{chunk}

请以"• "起始列出不超过{max_bullets}条要点，仅输出要点列表。"""

    prompt = f"<|im_start|>system\n{sys_prompt}<|im_end|>\n" \
             f"<|im_start|>user\n{user_prompt}<|im_end|>\n" \
             f"<|im_start|>assistant\n"

    inputs = tokenizer(prompt, return_tensors="pt")
    inputs = {k: v.to(model.device) for k, v in inputs.items() if k != "token_type_ids"}

    with torch.no_grad():
        out = model.generate(
            **inputs,
            max_new_tokens=320,
            temperature=0.2,
            top_p=0.9,
            do_sample=True,
            eos_token_id=tokenizer.eos_token_id,
            pad_token_id=tokenizer.pad_token_id
        )

    txt = tokenizer.decode(out[0], skip_special_tokens=False)
    s = txt.find("<|im_start|>assistant\n") + len("<|im_start|>assistant\n")
    e = txt.find("<|im_end|>", s)
    resp = txt[s:e] if e != -1 else txt[s:]

    bullets = []
    for line in resp.splitlines():
        line = line.strip(" \t•-·*")
        if line:
            bullets.append(line)
    return bullets[:max_bullets]

def build_facts_from_retrieval(tokenizer, model, topic: str, retrieved: List[Chunk]) -> Tuple[List[str], List[str]]:
    """从检索结果构建事实要点列表"""
    bullets = []
    sources = []

    print("提炼要点...")
    for ch in retrieved:
        sources.append(f"{ch.source}#chunk{ch.chunk_id}")
        chunk_bullets = summarize_chunk(tokenizer, model, topic, ch.text, max_bullets=5)
        bullets.extend(chunk_bullets)

    # 去重与截断
    seen, uniq = set(), []
    for b in bullets:
        key = re.sub(r"\s+", "", b)
        if key not in seen:
            seen.add(key)
            uniq.append(b)
        if len(uniq) >= MAX_FACTS:
            break

    return uniq, sorted(list(set(sources)))

# ------------------ 生成播客 JSON ------------------
def generate_podcast_from_topic_and_facts(tokenizer, model, topic: str,
                                          facts_bullets: List[str],
                                          sources: List[str]) -> str:
    """生成结构化播客JSON"""
    facts_text = "\n".join([f"- {b}" for b in facts_bullets]) if facts_bullets else "（无）"
    sources_text = ", ".join(sources) if sources else "（无）"

    sys_prompt = f"""你是专业的播客内容生成助手，能够根据主题和资料生成高质量的播客对话。

对话规范：
1. 开场：主持人说"欢迎来到XX，我是XX"
2. 结尾：只说"感谢收听"、"我们下期再见"等道别语，禁止重复开场的欢迎词
3. 结尾禁止出现："欢迎来到"、"欢迎收听XX，我是XX"等开场用语
4. 生成完整的JSON格式，包含三个段落(segments)
5. 每段对话要有实质内容，篇幅不少于{TARGET_LEN}字
6. 优先依据提供的资料要点，避免杜撰"""

    user_prompt = f"""请为以下主题生成一期高质量的播客对话：

主题：{topic}

资料来源：{sources_text}

核心要点：
{facts_text}

请直接输出完整的JSON格式，包含以下字段：
- podcastTitle: 播客标题
- episodeTitle: 本期主题
- host: 主持人姓名
- guests: 嘉宾列表
- topic_summary: 内容概述
- segments: 三个对话段落，每段包含segmentIndex, segmentTitle, summary, transcript"""

    prompt = f"<|im_start|>system\n{sys_prompt}<|im_end|>\n" \
             f"<|im_start|>user\n{user_prompt}<|im_end|>\n" \
             f"<|im_start|>assistant\n"

    inputs = tokenizer(prompt, return_tensors="pt")
    inputs = {k: v.to(model.device) for k, v in inputs.items() if k != "token_type_ids"}

    print(f"生成播客对话 (目标长度 ≥{TARGET_LEN}字)...")
    with torch.no_grad():
        out = model.generate(
            **inputs,
            max_new_tokens=MAX_NEW_TOKENS,
            temperature=TEMPERATURE,
            top_p=TOP_P,
            do_sample=True,
            eos_token_id=tokenizer.eos_token_id,
            pad_token_id=tokenizer.pad_token_id
        )

    generated_text = tokenizer.decode(out[0], skip_special_tokens=False)
    s = generated_text.find("<|im_start|>assistant\n") + len("<|im_start|>assistant\n")
    e = generated_text.find("<|im_end|>", s)
    resp = generated_text[s:e] if e != -1 else generated_text[s:]

    # 抽取第一个完整JSON
    start = resp.find("{")
    if start != -1:
        brace = 0
        for i in range(start, len(resp)):
            if resp[i] == "{":
                brace += 1
            elif resp[i] == "}":
                brace -= 1
                if brace == 0:
                    resp = resp[start:i+1]
                    break

    return resp.strip()

# ------------------ TTS音频生成集成 ------------------
def generate_audio_from_json(json_file: str, output_dir: str = "tts/audio"):
    """调用TTS系统生成音频"""
    try:
        import subprocess
        cmd = [
            "conda", "run", "-n", "broadcast",
            "python", "tts/tts_synthesis.py", json_file
        ]
        print(f"\n生成音频: {json_file}")
        result = subprocess.run(cmd, capture_output=True, text=True, timeout=600)

        if result.returncode == 0:
            # 从输出中提取生成的音频文件路径
            lines = result.stdout.split('\n')
            for line in lines:
                if "已生成" in line or "已保存" in line:
                    print(line)
            return True
        else:
            print(f"✗ 音频生成失败: {result.stderr}")
            return False
    except Exception as e:
        print(f"✗ 音频生成错误: {e}")
        return False

# ------------------ 主函数 ------------------
def main():
    ap = argparse.ArgumentParser(description="主题 + 文件/URL（RAG+FAISS）生成播客 JSON 和音频")
    ap.add_argument("--topic", type=str, required=False, help="播客主题")
    ap.add_argument("--files", type=str, nargs="*", default=[], help="PDF/PPTX/DOCX/MD/TXT文件或URL列表")
    ap.add_argument("--index-dir", type=str, default="rag_index", help="FAISS索引目录")
    ap.add_argument("--rebuild", action="store_true", help="强制重建索引")
    ap.add_argument("--out", type=str, default=None, help="输出JSON路径")
    ap.add_argument("--audio", action="store_true", help="生成TTS音频")
    ap.add_argument("--skip-rag", action="store_true", help="跳过RAG，仅使用主题生成")
    args = ap.parse_args()

    if not args.topic and not args.files:
        print("错误：至少提供 --topic 或 --files 之一")
        print("\n使用示例：")
        print("  1. 仅主题：python podcast_gen_rag_web.py --topic '人工智能的未来'")
        print("  2. 仅文件：python podcast_gen_rag_web.py --files paper.pdf slides.pptx")
        print("  3. 主题+文件：python podcast_gen_rag_web.py --topic 'AI医疗' --files research.pdf")
        print("  4. 公众号URL：python podcast_gen_rag_web.py --files 'https://mp.weixin.qq.com/s/xxx'")
        print("  5. 网页URL：python podcast_gen_rag_web.py --files 'https://example.com/article'")
        print("  6. 混合输入：python podcast_gen_rag_web.py --files paper.pdf 'https://mp.weixin.qq.com/s/xxx'")
        print("  7. 生成音频：添加 --audio 参数")
        sys.exit(1)

    # 设置输出路径
    if args.out is None:
        # 如果没有主题，从文件名生成一个标识
        if args.topic:
            topic_slug = re.sub(r'[^\w\u4e00-\u9fff]+', '_', args.topic)[:30]
        elif args.files:
            # 使用第一个文件名作为标识
            first_file = os.path.splitext(os.path.basename(args.files[0]))[0]
            topic_slug = re.sub(r'[^\w\u4e00-\u9fff]+', '_', first_file)[:30]
        else:
            # 使用时间戳避免覆盖
            import datetime
            topic_slug = datetime.datetime.now().strftime("%Y%m%d_%H%M%S")

        args.out = f"out/podcast_{topic_slug}.json"

    # 加载模型
    tokenizer, model = load_model()

    # 构建/加载索引（如果有文件）
    idx_pack = None
    if args.files and not args.skip_rag:
        # 验证文件存在（跳过URL）
        for f in args.files:
            if not is_url(f) and not os.path.exists(f):
                print(f"错误：文件不存在 - {f}")
                sys.exit(1)

        # 构建或加载索引
        if args.rebuild or need_rebuild(args.index_dir, args.files):
            print("\n构建 FAISS 索引...")
            idx_pack = build_index(args.files, args.index_dir)
            print(f"✓ 索引已构建 ({len(idx_pack.chunks)} 个文本块)")
        else:
            print("\n加载已存在的索引...")
            idx_pack = load_index(args.index_dir)
            print(f"✓ 索引已加载 ({len(idx_pack.chunks)} 个文本块)")

    # RAG 检索 → 事实要点
    facts_bullets, sources = [], []
    if idx_pack is not None:
        topic_for_query = args.topic or "基于提供的资料生成播客"
        print(f"\n检索相关内容...")
        retrieved = retrieve(idx_pack, topic_for_query, k=RETRIEVE_K, mmr_k=MMR_K)
        print(f"✓ 检索到 {len(retrieved)} 个相关文本块")

        if retrieved:
            facts_bullets, sources = build_facts_from_retrieval(
                tokenizer, model, topic_for_query, retrieved
            )
            print(f"✓ 提炼出 {len(facts_bullets)} 条核心要点")
        else:
            print("✗ 未找到相关内容")

    # 生成播客
    topic = args.topic or "基于所提供资料的播客"
    print(f"\n生成主题: {topic}")
    print("=" * 60)

    result = generate_podcast_from_topic_and_facts(
        tokenizer, model, topic, facts_bullets, sources
    )

    # 保存/校验JSON
    os.makedirs(os.path.dirname(args.out), exist_ok=True)
    try:
        obj = json.loads(result)
        print("\n✓ JSON 解析成功")

        # 统计字数
        total_chars = 0
        for seg in obj.get("segments", []):
            for turn in seg.get("transcript", []):
                total_chars += len(turn.get("line", ""))
        print(f"  总字数: {total_chars}")

        # 保存JSON - 使用生成的episodeTitle作为文件名
        # 先保存到临时文件
        with open(args.out, "w", encoding="utf-8") as f:
            json.dump(obj, f, ensure_ascii=False, indent=2)

        # 如果没有指定输出文件名，使用episodeTitle重命名
        if "--out" not in sys.argv:
            episode_title = obj.get("episodeTitle", "")
            if episode_title:
                # 清理标题作为文件名
                clean_title = re.sub(r'[^\w\u4e00-\u9fff]+', '_', episode_title)[:50]
                new_out = f"out/podcast_{clean_title}.json"

                # 如果新文件名与旧文件名不同，则重命名
                if new_out != args.out and not os.path.exists(new_out):
                    os.rename(args.out, new_out)
                    args.out = new_out
                    print(f"✓ 已保存: {args.out}")
                else:
                    print(f"✓ 已保存: {args.out}")
            else:
                print(f"✓ 已保存: {args.out}")
        else:
            print(f"✓ 已保存: {args.out}")

        # 生成音频（如果指定）
        if args.audio:
            audio_success = generate_audio_from_json(args.out)
            if audio_success:
                print("✓ 音频生成完成")
            else:
                print("✗ 音频生成失败，请检查TTS配置")

    except json.JSONDecodeError as e:
        print(f"\n✗ JSON解析失败: {e}")
        raw = args.out.replace(".json", "_raw.txt")
        with open(raw, "w", encoding="utf-8") as f:
            f.write(result)
        print(f"  原始输出已保存: {raw}")
        sys.exit(1)

if __name__ == "__main__":
    main()