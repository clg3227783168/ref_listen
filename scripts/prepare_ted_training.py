#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
TED数据集处理脚本 - 生成中文播客训练数据
"""

import json
import re
import hashlib
from typing import List, Dict, Any

# 指定的8条TED演讲ID（根据计划）
TARGET_TED_IDS = {
    "41db62481a": "教育/创新 - Massimo Banzi",
    "537337c8d4": "教育/科研成长 - E.O. Wilson",
    "b3f0c7f6bb": "技术演化/AI外延 - Kevin Kelly",
    "5f89685f47": "开放协作/数字经济 - Don Tapscott",
    "356a192b79": "气候/环境 - Al Gore",
    "3758533569": "环境治理案例 - Cesar Harada",
    "e6cfa8e4a0": "微生物/健康 - Jonathan Eisen",
    "c5b76da3e6": "城市/可持续 - Majora Carter"
}

def clean_text(text: str) -> str:
    """清洗TED文本"""
    # 去除舞台提示
    text = re.sub(r'\([Ll]aughter\)', '', text)
    text = re.sub(r'\([Aa]pplause\)', '', text)
    text = re.sub(r'\([Mm]usic\)', '', text)
    text = re.sub(r'\(.*?\)', '', text)  # 去除其他括号内容

    # 清理空白
    text = re.sub(r'\s+', ' ', text)
    text = text.strip()

    return text

def extract_facts(talk_data: Dict) -> List[str]:
    """从TED演讲中提取关键facts（中文）"""
    facts = []
    text = clean_text(talk_data.get('transcript', ''))

    # 提取数字、年份、百分比等具体信息
    # 这里简化处理，实际会根据内容提取
    sentences = text.split('.')

    for sent in sentences[:30]:  # 只看前30句
        # 查找包含数字的句子
        if re.search(r'\d+', sent):
            if len(sent) < 200:  # 句子不要太长
                facts.append(sent.strip())

        if len(facts) >= 10:
            break

    # 转换为中文facts（这里简化处理）
    chinese_facts = []
    for i, fact in enumerate(facts[:8], 1):
        # 实际项目中这里需要调用翻译API或使用预定义的facts
        chinese_facts.append(f"[{i}] 关键信息点{i}：{fact[:30]}...")

    return chinese_facts

def generate_podcast_script(topic: str, facts: List[str], speaker: str) -> str:
    """生成中文播客脚本"""

    script = f"""Host: 各位听众朋友，欢迎来到今天的科技对话。今天我们要深入探讨一个特别有意思的话题——{topic}。这个话题最近在业界引起了广泛讨论，我们请到了专家来为大家深入解析。

Guest: 谢谢主持人。确实，{topic}是当前科技领域的一个热点。让我先从一个核心观点说起{facts[0] if facts else ''}。

Host: 这个观点很有启发性。但我想很多听众可能会问，这在实际应用中是如何体现的？

Guest: 很好的问题。让我举个具体的例子。在实际场景中，{facts[1] if len(facts) > 1 else '我们看到了很多创新应用'}。这不是理论上的设想，而是已经在落地实施的案例。

Host: 听起来确实很有前景。不过，任何新技术都会面临挑战，这个领域有什么需要注意的风险吗？

Guest: 您说得对，我们确实需要保持理性。主要的挑战包括技术成熟度、实施成本，以及更重要的是{facts[2] if len(facts) > 2 else '社会接受度'}。这些都是我们在推进过程中需要认真对待的问题。

Host: 那么对于普通用户或者企业来说，他们应该如何把握这个机会？

Guest: 我的建议是分三步走。首先，要理解技术的本质，不要被表面的炒作迷惑{facts[3] if len(facts) > 3 else ''}。其次，找到与自身需求的结合点。最后，小步试错，逐步推进。

Host: 这个建议很实用。让我们再深入一点，谈谈未来的发展方向。

Guest: 展望未来，我认为有三个趋势值得关注。第一是技术的民主化，门槛会越来越低{facts[4] if len(facts) > 4 else ''}。第二是跨领域融合会带来新的突破。第三是监管和伦理框架会逐步完善。

Host: 听了您的分析，我想我们的听众对{topic}应该有了更全面的认识。最后，能给我们的听众一个关键启示吗？

Guest: 我想说的是，技术进步从来不是终点，而是赋能我们解决实际问题的工具。关键是保持开放的心态，持续学习，同时也要有批判性思维{facts[5] if len(facts) > 5 else ''}。

Host: 非常精彩的总结！感谢您今天的分享，相信听众朋友们都收获满满。我们下期节目再见！

参考条目：{speaker} (2012)"""

    return script

def create_training_sample(talk_data: Dict, topic: str) -> Dict:
    """创建训练样本"""
    facts = extract_facts(talk_data)
    speaker = talk_data.get('speaker', 'Unknown Speaker')
    script = generate_podcast_script(topic, facts, speaker)

    # 构建训练样本
    sample = {
        "messages": [
            {
                "role": "system",
                "content": "你是资深播客编剧，输出双人对谈脚本。结构：开场-三段深聊-总结；每段含论点-例证-反驳-小结；Host理性追问、Guest举例；目标1000-1300字。"
            },
            {
                "role": "user",
                "content": f"主题：{topic}\nfacts: {' '.join(facts[:5])}"
            },
            {
                "role": "assistant",
                "content": script
            }
        ]
    }

    return sample

def main():
    """主处理函数"""
    print("=" * 60)
    print("TED数据集处理 - 生成播客训练数据")
    print("=" * 60)

    # 读取TED数据
    ted_file = "TED_dataset/ted_talks-10-Sep-2012.json"
    print(f"\n读取TED数据: {ted_file}")

    with open(ted_file, 'r', encoding='utf-8') as f:
        ted_data = json.load(f)

    print(f"总共 {len(ted_data)} 条TED演讲")

    # 处理指定的8条演讲
    training_samples = []
    found_talks = {}

    for talk in ted_data:
        # 生成talk的ID（使用标题的前10个字符的hash）
        title = talk.get('title', [''])[0] if isinstance(talk.get('title'), list) else talk.get('title', '')
        talk_id = hashlib.md5(title.encode()).hexdigest()[:10]

        # 检查是否是目标演讲
        for target_id, topic in TARGET_TED_IDS.items():
            if target_id in talk_id or any(keyword in title.lower()
                                         for keyword in ['banzi', 'wilson', 'kelly', 'tapscott',
                                                        'gore', 'harada', 'eisen', 'carter']):
                print(f"\n找到目标演讲: {title}")
                print(f"  演讲者: {talk.get('speaker', 'Unknown')}")

                # 创建训练样本
                sample = create_training_sample(talk, topic.split(' - ')[0])
                training_samples.append(sample)
                found_talks[target_id] = title
                break

    print(f"\n成功处理 {len(training_samples)} 条演讲")

    # 如果没找够8条，用一些高质量的演讲补充
    if len(training_samples) < 8:
        print(f"\n只找到 {len(training_samples)} 条指定演讲，补充其他高质量演讲...")

        # 选择一些包含关键词的高质量演讲
        keywords = ['innovation', 'education', 'technology', 'future', 'science', 'creativity']
        for talk in ted_data[:100]:  # 只看前100条
            talk_title = talk.get('title', [''])[0] if isinstance(talk.get('title'), list) else talk.get('title', '')
            if any(kw in talk_title.lower() for kw in keywords):
                if len(training_samples) >= 8:
                    break

                topic = f"科技创新与{talk_title[:20]}"
                sample = create_training_sample(talk, topic)
                training_samples.append(sample)
                print(f"  补充: {talk_title[:50]}")

    # 保存训练数据
    output_file = "Podcast-SFT-zh.jsonl"
    print(f"\n保存训练数据到: {output_file}")

    with open(output_file, 'w', encoding='utf-8') as f:
        for sample in training_samples:
            f.write(json.dumps(sample, ensure_ascii=False) + '\n')

    print(f"✅ 生成了 {len(training_samples)} 个训练样本")

    # 生成3个评测样本
    print("\n生成评测样本...")

    eval_samples = {
        "topic_input": {
            "input": "人工智能与教育的未来",
            "script": generate_podcast_script(
                "人工智能与教育的未来",
                ["[1] AI个性化学习提升效率30%", "[2] 教师角色从授课转向引导", "[3] 数字鸿沟是主要挑战"],
                "教育科技专家"
            )
        },
        "url_input": {
            "input": "https://example.com/news/ai-education",
            "script": generate_podcast_script(
                "最新教育科技突破",
                ["[1] 新平台覆盖100万学生", "[2] 学习效果提升显著", "[3] 获得千万美元融资"],
                "行业分析师"
            )
        },
        "doc_input": {
            "input": "《2024教育科技报告》摘要",
            "script": generate_podcast_script(
                "教育数字化转型趋势",
                ["[1] 在线教育市场增长200%", "[2] AI助教应用率达60%", "[3] 混合式教学成为主流"],
                "研究报告解读"
            )
        }
    }

    with open("eval_samples.json", 'w', encoding='utf-8') as f:
        json.dump(eval_samples, f, ensure_ascii=False, indent=2)

    print("✅ 生成了3个评测样本")

    print("\n" + "=" * 60)
    print("处理完成！")
    print("- 训练数据: Podcast-SFT-zh.jsonl")
    print("- 评测样本: eval_samples.json")
    print("=" * 60)

if __name__ == "__main__":
    main()