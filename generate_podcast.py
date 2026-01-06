#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
测试 Hunyuan 微调后的模型
"""

import torch
from transformers import AutoTokenizer, AutoModelForCausalLM
from peft import PeftModel
import json
import sys

# 配置
MODEL_PATH = "models/Hunyuan-7B-Instruct"
LORA_PATH = "train/output/hunyuan_lora"

def load_model():
    """加载基础模型和LoRA"""
    print("加载模型...")

    tokenizer = AutoTokenizer.from_pretrained(
        MODEL_PATH,
        trust_remote_code=True,
        use_fast=False
    )

    base_model = AutoModelForCausalLM.from_pretrained(
        MODEL_PATH,
        trust_remote_code=True,
        torch_dtype=torch.bfloat16,
        device_map="auto"
    )

    # 加载LoRA权重
    model = PeftModel.from_pretrained(base_model, LORA_PATH)
    model = model.merge_and_unload()  # 合并LoRA权重

    print("✓ 模型加载完成")
    return tokenizer, model

def generate_podcast(tokenizer, model, topic):
    """生成播客对话"""

    # 构建prompt
    prompt = f"""<|im_start|>system
你是一个专业的播客内容生成助手，能够根据主题生成高质量的播客对话。

对话规范：
1. 开场：主持人开场时可以说"欢迎来到XX，我是XX"
2. 结尾：嘉宾或主持人告别时只说"感谢收听"、"我们下期再见"等道别语，不要重复开场的欢迎词
3. 结尾禁止出现："欢迎来到"、"欢迎收听XX，我是XX"等开场用语<|im_end|>
<|im_start|>user
请为以下主题生成一期高质量的播客对话：{topic}<|im_end|>
<|im_start|>assistant
"""

    print(f"\n生成主题: {topic}")
    print("=" * 60)

    # Tokenize
    inputs = tokenizer(prompt, return_tensors="pt")
    # 移除不需要的 token_type_ids
    inputs = {k: v.to(model.device) for k, v in inputs.items() if k != "token_type_ids"}

    # 生成
    with torch.no_grad():
        outputs = model.generate(
            **inputs,
            max_new_tokens=4000,
            temperature=0.7,
            top_p=0.9,
            do_sample=True,
            eos_token_id=tokenizer.eos_token_id,
            pad_token_id=tokenizer.pad_token_id
        )

    # 解码
    generated_text = tokenizer.decode(outputs[0], skip_special_tokens=False)

    # 提取assistant的回复
    assistant_start = generated_text.find("<|im_start|>assistant\n") + len("<|im_start|>assistant\n")
    assistant_end = generated_text.find("<|im_end|>", assistant_start)

    if assistant_end == -1:
        assistant_response = generated_text[assistant_start:]
    else:
        assistant_response = generated_text[assistant_start:assistant_end]

    # 清理可能的结束标记
    assistant_response = assistant_response.replace("</answer>", "").replace("<|eos|>", "")

    # 清理多余的结束标记（如 </|im_end|>）
    if "</|im_end|>" in assistant_response:
        assistant_response = assistant_response[:assistant_response.find("</|im_end|>")]

    # 如果有<think>和<answer>标签，只保留第一个完整JSON
    if "<think>" in assistant_response or "<answer>" in assistant_response:
        # 移除这些标签
        assistant_response = assistant_response.replace("<think>", "").replace("</think>", "")
        assistant_response = assistant_response.replace("<answer>", "").replace("</answer>", "")

    # 找到第一个完整的JSON（从第一个{到第一个完整结束的}）
    start = assistant_response.find("{")
    if start != -1:
        # 找到匹配的结束}
        brace_count = 0
        for i in range(start, len(assistant_response)):
            if assistant_response[i] == '{':
                brace_count += 1
            elif assistant_response[i] == '}':
                brace_count -= 1
                if brace_count == 0:
                    assistant_response = assistant_response[start:i+1]
                    break

    return assistant_response.strip()

def main():
    if len(sys.argv) < 2:
        print("用法: python generate_podcast.py <主题>")
        print("示例: python generate_podcast.py \"AI在医疗领域的应用\"")
        sys.exit(1)

    topic = sys.argv[1]

    # 加载模型
    tokenizer, model = load_model()

    # 生成
    result = generate_podcast(tokenizer, model, topic)

    # 尝试解析JSON
    try:
        podcast_json = json.loads(result)
        print("\n✓ 生成的JSON格式正确")
        print(f"\n播客标题: {podcast_json.get('podcastTitle', 'N/A')}")
        print(f"集数标题: {podcast_json.get('episodeTitle', 'N/A')}")
        print(f"主持人: {podcast_json.get('host', 'N/A')}")
        print(f"嘉宾: {', '.join(podcast_json.get('guests', []))}")
        print(f"幕数: {len(podcast_json.get('segments', []))}")

        # 保存结果
        output_file = f"out/output_{topic[:20].replace('/', '_')}.json"
        with open(output_file, 'w', encoding='utf-8') as f:
            json.dump(podcast_json, f, ensure_ascii=False, indent=2)
        print(f"\n✓ 结果已保存至: {output_file}")

    except json.JSONDecodeError as e:
        print(f"\n✗ JSON解析失败: {str(e)}")
        print("\n原始输出:")
        print(result[:500])

        # 保存原始输出
        with open("out/output_raw.txt", 'w', encoding='utf-8') as f:
            f.write(result)
        print("\n完整输出已保存至: out/output_raw.txt")

if __name__ == "__main__":
    main()
