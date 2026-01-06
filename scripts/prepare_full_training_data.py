#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
完整训练数据准备 - 生成训练集、验证集、测试集
"""

import json
import random
import os
from typing import List, Dict, Tuple

def load_ted_samples() -> List[Dict]:
    """加载TED生成的样本"""
    samples = []
    if os.path.exists("Podcast-SFT-zh.jsonl"):
        with open("Podcast-SFT-zh.jsonl", 'r', encoding='utf-8') as f:
            for line in f:
                samples.append(json.loads(line))
    return samples

def load_existing_samples() -> List[Dict]:
    """加载现有的训练样本"""
    samples = []

    # 加载原始训练数据
    if os.path.exists("data/processed/sft.jsonl"):
        with open("data/processed/sft.jsonl", 'r', encoding='utf-8') as f:
            for line in f:
                try:
                    data = json.loads(line)
                    # 转换为messages格式
                    messages = [
                        {"role": "system", "content": data.get('system', '')},
                        {"role": "user", "content": data.get('instruction', '') + '\n' + data.get('input', '')},
                        {"role": "assistant", "content": data.get('output', '')}
                    ]
                    samples.append({"messages": messages})
                except:
                    continue

    return samples

def augment_samples(samples: List[Dict]) -> List[Dict]:
    """数据增强 - 生成更多样化的训练样本"""
    augmented = []

    topics = [
        "人工智能的伦理与法律边界",
        "量子计算对密码学的影响",
        "基因编辑技术的医疗应用",
        "元宇宙中的经济体系设计",
        "碳中和目标下的能源转型",
        "脑机接口技术的未来展望",
        "区块链在供应链管理中的应用",
        "自动驾驶的安全性挑战",
        "生物多样性保护的科技手段",
        "太空探索的商业化进程",
        "数字孪生在工业4.0中的应用",
        "合成生物学的产业化前景",
        "6G通信技术的发展方向",
        "可持续农业的智能化解决方案",
        "深海资源开发的技术突破"
    ]

    for topic in topics:
        # 生成不同风格的播客对话
        styles = ["深度技术分析", "案例讨论", "趋势展望"]
        for style in styles:
            sample = {
                "messages": [
                    {
                        "role": "system",
                        "content": f"你是资深播客编剧，创作{style}风格的双人对谈脚本。要求信息密度高、观点新颖、论证充分。每段对话200-400字。"
                    },
                    {
                        "role": "user",
                        "content": f"主题：{topic}\n风格：{style}\n要求：深入浅出，既专业又通俗"
                    },
                    {
                        "role": "assistant",
                        "content": generate_sample_dialogue(topic, style)
                    }
                ]
            }
            augmented.append(sample)

    return augmented

def generate_sample_dialogue(topic: str, style: str) -> str:
    """生成示例对话（这里简化处理，实际应该更复杂）"""
    template = f"""Host: 各位听众朋友，欢迎来到今天的科技深度谈。今天我们要探讨的是{topic}，这是一个既前沿又充满挑战的话题。

Guest: 确实，{topic}代表着科技发展的最新方向。从{style}的角度来看，我们需要关注几个核心维度。首先是技术本身的成熟度，其次是应用场景的可行性，最后是社会接受度和监管框架。

Host: 您提到的这三个维度很有启发性。能否结合具体案例，深入分析一下技术成熟度的问题？我相信很多听众都想了解，目前这个领域到底发展到什么程度了。

Guest: 当然。以最近的突破为例，研究团队已经实现了关键技术指标的大幅提升。比如效率提高了40%，成本降低了60%，这在五年前是不可想象的。但同时我们也要看到，从实验室到大规模应用还有很长的路要走。

Host: 这个数据很有说服力。但我想很多人会担心，技术进步这么快，会不会带来一些风险？特别是在安全性和可控性方面。

Guest: 您的担忧很有道理。事实上，业界已经意识到这个问题。目前有三种主要的应对策略：一是建立严格的测试标准，二是引入多层次的安全机制，三是加强国际合作制定统一规范。这些措施正在逐步落实。

Host: 听起来确实是一个系统工程。那么对于普通用户或企业来说，他们应该如何参与到这个变革中？有什么实际的建议吗？

Guest: 我建议采取渐进式的参与策略。首先，要持续关注技术发展动态，了解基本原理和应用边界。其次，可以从小规模试点开始，积累经验。最重要的是，要建立跨部门的协作机制，因为这类创新往往需要多方配合。

Host: 非常实用的建议。最后，您对这个领域未来五到十年的发展有什么预测？

Guest: 我认为未来会呈现三大趋势：技术融合加速、应用场景爆发、监管体系完善。特别是技术融合这一点，{topic}将与其他前沿技术深度结合，产生意想不到的创新应用。这是一个充满机遇的时代。

Host: 感谢您的精彩分享！相信今天的讨论让大家对{topic}有了更深入的认识。我们下期再见！"""

    return template

def split_dataset(samples: List[Dict], ratios: Tuple[float, float, float] = (0.8, 0.1, 0.1)) -> Dict:
    """划分数据集"""
    random.shuffle(samples)
    total = len(samples)

    train_size = int(total * ratios[0])
    val_size = int(total * ratios[1])

    train_set = samples[:train_size]
    val_set = samples[train_size:train_size + val_size]
    test_set = samples[train_size + val_size:]

    return {
        "train": train_set,
        "validation": val_set,
        "test": test_set
    }

def main():
    print("="*60)
    print("准备完整训练数据集")
    print("="*60)

    # 加载所有样本
    ted_samples = load_ted_samples()
    existing_samples = load_existing_samples()

    print(f"TED样本: {len(ted_samples)}")
    print(f"现有样本: {len(existing_samples)}")

    # 生成增强样本
    print("\n生成增强样本...")
    augmented_samples = augment_samples(ted_samples)
    print(f"增强样本: {len(augmented_samples)}")

    # 合并所有样本
    all_samples = ted_samples + augmented_samples + existing_samples[:100]  # 限制现有样本数量
    print(f"\n总样本数: {len(all_samples)}")

    # 划分数据集
    datasets = split_dataset(all_samples, ratios=(0.7, 0.15, 0.15))

    print("\n数据集划分:")
    print(f"  训练集: {len(datasets['train'])} 样本")
    print(f"  验证集: {len(datasets['validation'])} 样本")
    print(f"  测试集: {len(datasets['test'])} 样本")

    # 保存数据集
    output_dir = "data/podcast_full"
    os.makedirs(output_dir, exist_ok=True)

    # 保存训练集
    with open(f"{output_dir}/train.jsonl", 'w', encoding='utf-8') as f:
        for sample in datasets['train']:
            f.write(json.dumps(sample, ensure_ascii=False) + '\n')

    # 保存验证集
    with open(f"{output_dir}/validation.jsonl", 'w', encoding='utf-8') as f:
        for sample in datasets['validation']:
            f.write(json.dumps(sample, ensure_ascii=False) + '\n')

    # 保存测试集
    with open(f"{output_dir}/test.jsonl", 'w', encoding='utf-8') as f:
        for sample in datasets['test']:
            f.write(json.dumps(sample, ensure_ascii=False) + '\n')

    print(f"\n✅ 数据集已保存到: {output_dir}/")
    print("  - train.jsonl")
    print("  - validation.jsonl")
    print("  - test.jsonl")

    # 生成数据统计报告
    stats = {
        "total_samples": len(all_samples),
        "train_samples": len(datasets['train']),
        "val_samples": len(datasets['validation']),
        "test_samples": len(datasets['test']),
        "sources": {
            "ted": len(ted_samples),
            "augmented": len(augmented_samples),
            "existing": min(100, len(existing_samples))
        }
    }

    with open(f"{output_dir}/dataset_stats.json", 'w', encoding='utf-8') as f:
        json.dump(stats, f, ensure_ascii=False, indent=2)

    print("\n📊 数据统计已保存到: dataset_stats.json")

if __name__ == "__main__":
    main()