#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
将 Claude 生成的 JSON 转换为训练格式
"""

import json
import os
from sklearn.model_selection import train_test_split

INPUT_DIR = "data/claude_generated"
OUTPUT_DIR = "data/podcast_claude"

def convert_to_training_format(json_data, topic):
    """
    将 Claude JSON 转换为 Hunyuan 训练格式

    输入格式 (Claude):
    {
      "podcastTitle": "...",
      "episodeTitle": "...",
      "host": "...",
      "guests": [...],
      "topic_summary": "...",
      "segments": [
        {
          "segmentIndex": 1,
          "segmentTitle": "...",
          "summary": "...",
          "transcript": [
            {"speaker": "host", "line": "..."},
            {"speaker": "guest", "line": "..."}
          ]
        }
      ]
    }

    输出格式 (训练):
    {
      "instruction": "请为以下主题生成一期高质量的播客对话：{topic}",
      "input": "",
      "output": "{完整的JSON字符串}"
    }
    """

    # 构建 instruction
    instruction = f"请为以下主题生成一期高质量的播客对话：{topic}"

    # output 就是完整的 JSON（保持原格式）
    output = json.dumps(json_data, ensure_ascii=False, indent=2)

    return {
        "instruction": instruction,
        "input": "",
        "output": output
    }

def main():
    os.makedirs(OUTPUT_DIR, exist_ok=True)

    print("读取 Claude 生成的数据...")
    all_data = []

    # 读取所有 JSON 文件
    json_files = sorted([f for f in os.listdir(INPUT_DIR) if f.endswith('.json')])

    for filename in json_files:
        filepath = os.path.join(INPUT_DIR, filename)

        try:
            with open(filepath, 'r', encoding='utf-8') as f:
                data = json.load(f)

            # 从文件名提取主题
            # 格式: claude_001_主题名.json
            topic = filename.split('_', 2)[2].replace('.json', '')

            # 转换格式
            training_sample = convert_to_training_format(data, topic)
            all_data.append(training_sample)

        except Exception as e:
            print(f"  ✗ 处理失败: {filename} - {str(e)}")

    print(f"成功读取 {len(all_data)} 个样本")

    # 划分训练集和验证集 (90% 训练, 10% 验证)
    train_data, val_data = train_test_split(all_data, test_size=0.1, random_state=42)

    print(f"训练集: {len(train_data)} 样本")
    print(f"验证集: {len(val_data)} 样本")

    # 保存为 JSONL 格式
    train_file = os.path.join(OUTPUT_DIR, 'train.jsonl')
    val_file = os.path.join(OUTPUT_DIR, 'val.jsonl')

    with open(train_file, 'w', encoding='utf-8') as f:
        for sample in train_data:
            f.write(json.dumps(sample, ensure_ascii=False) + '\n')

    with open(val_file, 'w', encoding='utf-8') as f:
        for sample in val_data:
            f.write(json.dumps(sample, ensure_ascii=False) + '\n')

    print(f"\n✓ 训练数据已保存:")
    print(f"  - {train_file}")
    print(f"  - {val_file}")

    # 显示示例
    print(f"\n训练样本示例（前100字符）:")
    print(f"instruction: {train_data[0]['instruction']}")
    print(f"output: {train_data[0]['output'][:100]}...")

if __name__ == "__main__":
    main()
