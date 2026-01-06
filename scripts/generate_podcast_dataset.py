#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
完整的中文播客训练数据生成Pipeline
包含数据体检、去重、增强等功能
"""

import json
import os
import re
import random
import hashlib
from pathlib import Path
from typing import List, Dict, Tuple, Set
from collections import defaultdict
import argparse
from datetime import datetime

# ==================== 系统提示词模板 ====================

SYSTEM_PROMPT_TEMPLATE = """你是资深播客编剧,输出双人对谈脚本。

**核心结构(5段式)**:
1. 开场白(Opener): 引入主题,激发兴趣
2. 第一段(Topic 1): 核心概念/背景介绍
3. 第二段(Topic 2): 深入分析/案例展开
4. 第三段(Topic 3): 挑战与反思/未来展望
5. 总结(Outro): 关键要点回顾,行动建议

**角色分工**:
- Host: 理性追问、承上启下、代表听众视角
- Guest: 专业讲解、举例论证、分享见解

**质量标准**:
- 每段≥4轮对话,总轮次≥8轮
- 信息密度高:每段≥2个具体论点/案例/数据
- 目标长度: 1000-1300字
- 自然口语化,避免"本章聚焦"、"要点"等写作术语
- 使用[1][2][3]标号引用facts中的关键信息

**避免重复模板**:
开场词库: {openers}
承接词库: {bridges}
结尾词库: {outros}

请严格按照此结构生成高质量播客对话脚本。"""

OPENERS = [
    "各位听众朋友,欢迎来到今天的科技对话。今天我们要深入探讨一个特别有意思的话题——{topic}。",
    "大家好,我是主持人,今天我们邀请到专家一起聊聊{topic}这个热门话题。",
    "欢迎收听本期节目,今天的主题是{topic},这个话题最近在业界引起了广泛讨论。",
    "Hello大家好!今天我们要探索一个令人着迷的领域——{topic}。",
]

BRIDGES = [
    "让我们再深入一点,谈谈",
    "这个角度很有启发,不过我想进一步追问",
    "说到这里,我想到一个相关的问题",
    "听起来很有意思,那么具体来说",
]

OUTROS = [
    "非常精彩的总结!感谢您今天的分享,相信听众朋友们都收获满满。我们下期节目再见!",
    "今天的讨论到这里就告一段落了,感谢大家的收听,我们下次再会!",
    "时间过得真快,今天的对话就到这里。感谢专家的深入分享,我们下期见!",
]

# ==================== 辅助函数 ====================

def load_jsonl(file_path: str) -> List[Dict]:
    """加载JSONL文件"""
    data = []
    if not os.path.exists(file_path):
        print(f"警告: 文件不存在 {file_path}")
        return data

    with open(file_path, 'r', encoding='utf-8') as f:
        for line_num, line in enumerate(f, 1):
            line = line.strip()
            if not line:
                continue
            try:
                data.append(json.loads(line))
            except json.JSONDecodeError as e:
                print(f"警告: 第{line_num}行JSON解析失败: {e}")
    return data

def save_jsonl(data: List[Dict], file_path: str):
    """保存为JSONL格式"""
    os.makedirs(os.path.dirname(file_path), exist_ok=True)
    with open(file_path, 'w', encoding='utf-8') as f:
        for item in data:
            f.write(json.dumps(item, ensure_ascii=False) + '\n')
    print(f"已保存 {len(data)} 条数据到 {file_path}")

def extract_topic_from_user_content(user_content: str) -> str:
    """从user content中提取主题"""
    # 匹配 "主题:" 或 "主题="
    match = re.search(r'主题[:=]\s*([^\n]+)', user_content)
    if match:
        topic = match.group(1).strip()
        # 移除多余的前缀
        topic = re.sub(r'^[/\ufeff]+', '', topic)
        return topic
    return "未知主题"

def count_chinese_chars(text: str) -> int:
    """统计中文字符数量"""
    return len(re.findall(r'[\u4e00-\u9fff]', text))

def count_dialogue_rounds(text: str) -> int:
    """统计对话轮数"""
    # 统计Host:和Guest:出现的次数
    host_count = len(re.findall(r'\bHost:', text))
    guest_count = len(re.findall(r'\bGuest:', text))
    return host_count + guest_count

def count_sections(text: str) -> int:
    """统计段落数(粗略估计)"""
    # 统计\n\n出现的次数
    sections = len(re.split(r'\n\s*\n', text.strip()))
    return sections

# ==================== MD5去重 ====================

def compute_md5(text: str) -> str:
    """计算文本的MD5哈希值"""
    return hashlib.md5(text.encode('utf-8')).hexdigest()

# ==================== SimHash近似去重 ====================

class SimHash:
    """SimHash算法实现用于近似去重"""

    def __init__(self, text: str, hash_bits: int = 64):
        self.hash_bits = hash_bits
        self.hash = self._simhash(text)

    def _simhash(self, text: str) -> int:
        """计算SimHash值"""
        # 分词(简单按字符)
        tokens = list(text)
        if not tokens:
            return 0

        # 初始化向量
        v = [0] * self.hash_bits

        for token in tokens:
            # 计算token的hash
            h = hash(token)
            for i in range(self.hash_bits):
                bitmask = 1 << i
                if h & bitmask:
                    v[i] += 1
                else:
                    v[i] -= 1

        # 生成指纹
        fingerprint = 0
        for i in range(self.hash_bits):
            if v[i] >= 0:
                fingerprint |= 1 << i

        return fingerprint

    def hamming_distance(self, other: 'SimHash') -> int:
        """计算汉明距离"""
        x = (self.hash ^ other.hash) & ((1 << self.hash_bits) - 1)
        distance = 0
        while x:
            distance += 1
            x &= x - 1
        return distance

    def similarity(self, other: 'SimHash') -> float:
        """计算相似度 0-1"""
        distance = self.hamming_distance(other)
        return 1 - distance / self.hash_bits

# ==================== 数据体检 ====================

class DataHealthChecker:
    """数据质量检查器"""

    def __init__(self,
                 min_length: int = 1000,
                 max_length: int = 1300,
                 min_rounds: int = 8,
                 min_sections: int = 5,
                 min_chinese_ratio: float = 0.6):
        self.min_length = min_length
        self.max_length = max_length
        self.min_rounds = min_rounds
        self.min_sections = min_sections
        self.min_chinese_ratio = min_chinese_ratio

    def check(self, sample: Dict) -> Tuple[bool, List[str]]:
        """
        检查单个样本的质量
        返回: (是否通过, 失败原因列表)
        """
        issues = []

        try:
            messages = sample.get('messages', [])
            if len(messages) != 3:
                issues.append(f"消息数量错误: {len(messages)}, 期望3")
                return False, issues

            system_msg = messages[0].get('content', '')
            user_msg = messages[1].get('content', '')
            assistant_msg = messages[2].get('content', '')

            # 1. 检查角色
            if messages[0].get('role') != 'system':
                issues.append("第一条消息角色应为system")
            if messages[1].get('role') != 'user':
                issues.append("第二条消息角色应为user")
            if messages[2].get('role') != 'assistant':
                issues.append("第三条消息角色应为assistant")

            # 2. 检查长度
            char_count = count_chinese_chars(assistant_msg)
            if char_count < self.min_length * 0.8:  # 允许20%误差
                issues.append(f"长度不足: {char_count}字 < {self.min_length*0.8}字")
            elif char_count > self.max_length * 1.2:
                issues.append(f"长度过长: {char_count}字 > {self.max_length*1.2}字")

            # 3. 检查对话轮数
            rounds = count_dialogue_rounds(assistant_msg)
            if rounds < self.min_rounds:
                issues.append(f"对话轮数不足: {rounds}轮 < {self.min_rounds}轮")

            # 4. 检查Host/Guest存在性
            if 'Host:' not in assistant_msg:
                issues.append("缺少Host角色")
            if 'Guest:' not in assistant_msg:
                issues.append("缺少Guest角色")

            # 5. 检查中文比例
            total_chars = len(assistant_msg)
            if total_chars > 0:
                chinese_ratio = char_count / total_chars
                if chinese_ratio < self.min_chinese_ratio:
                    issues.append(f"中文比例过低: {chinese_ratio:.2%} < {self.min_chinese_ratio:.0%}")

            # 6. 检查引用标号(可选)
            citations = re.findall(r'\[(\d+)\]', assistant_msg)
            if len(citations) > 0:
                # 检查标号是否连续
                citation_nums = sorted(set(int(c) for c in citations))
                if citation_nums and citation_nums[0] != 1:
                    issues.append(f"引用标号不从1开始: {citation_nums}")

            return len(issues) == 0, issues

        except Exception as e:
            issues.append(f"检查过程出错: {str(e)}")
            return False, issues

# ==================== 去重器 ====================

class Deduplicator:
    """综合去重器: MD5精确去重 + SimHash近似去重"""

    def __init__(self, simhash_threshold: float = 0.85):
        self.simhash_threshold = simhash_threshold
        self.md5_set: Set[str] = set()
        self.simhash_list: List[Tuple[SimHash, Dict]] = []
        self.topic_counter: Dict[str, int] = defaultdict(int)

    def is_duplicate(self, sample: Dict) -> Tuple[bool, str]:
        """
        判断是否重复
        返回: (是否重复, 原因)
        """
        try:
            assistant_msg = sample['messages'][2]['content']

            # 1. MD5精确去重
            md5_hash = compute_md5(assistant_msg)
            if md5_hash in self.md5_set:
                return True, "MD5精确重复"

            # 2. SimHash近似去重
            simhash = SimHash(assistant_msg)
            for existing_simhash, _ in self.simhash_list:
                similarity = simhash.similarity(existing_simhash)
                if similarity >= self.simhash_threshold:
                    return True, f"SimHash相似度过高: {similarity:.2%}"

            # 不重复,添加到集合中
            self.md5_set.add(md5_hash)
            self.simhash_list.append((simhash, sample))

            # 统计主题
            user_content = sample['messages'][1]['content']
            topic = extract_topic_from_user_content(user_content)
            self.topic_counter[topic] += 1

            return False, ""

        except Exception as e:
            return True, f"去重检查出错: {str(e)}"

    def get_topic_distribution(self) -> Dict[str, int]:
        """获取主题分布"""
        return dict(self.topic_counter)

# ==================== 样本增强 ====================

class SampleAugmentor:
    """样本增强器: 生成变体样本"""

    STYLE_VARIATIONS = [
        "更通俗易懂",
        "更专业深入",
        "更幽默风趣",
        "更简洁明快",
    ]

    PACE_VARIATIONS = [
        "节奏更快,信息更密集",
        "节奏更慢,讲解更详细",
    ]

    def __init__(self, variation_prob: float = 0.3, max_variations: int = 2):
        self.variation_prob = variation_prob
        self.max_variations = max_variations

    def augment(self, sample: Dict) -> List[Dict]:
        """
        生成样本变体
        返回: 变体样本列表(不包含原样本)
        """
        variations = []

        # 决定是否生成变体
        if random.random() > self.variation_prob:
            return variations

        # 生成1-2个变体
        num_variations = random.randint(1, self.max_variations)

        for i in range(num_variations):
            variation_type = random.choice(['style', 'pace', 'example'])

            if variation_type == 'style':
                variations.append(self._style_variation(sample))
            elif variation_type == 'pace':
                variations.append(self._pace_variation(sample))
            else:
                variations.append(self._example_variation(sample))

        return variations

    def _style_variation(self, sample: Dict) -> Dict:
        """生成风格变体"""
        new_sample = json.loads(json.dumps(sample))  # 深拷贝
        style = random.choice(self.STYLE_VARIATIONS)

        # 修改system prompt
        system_content = new_sample['messages'][0]['content']
        new_sample['messages'][0]['content'] = f"{system_content}\n\n**特别要求**: 对话风格要{style}。"

        return new_sample

    def _pace_variation(self, sample: Dict) -> Dict:
        """生成节奏变体"""
        new_sample = json.loads(json.dumps(sample))
        pace = random.choice(self.PACE_VARIATIONS)

        system_content = new_sample['messages'][0]['content']
        new_sample['messages'][0]['content'] = f"{system_content}\n\n**特别要求**: {pace}。"

        return new_sample

    def _example_variation(self, sample: Dict) -> Dict:
        """生成案例变体"""
        new_sample = json.loads(json.dumps(sample))

        system_content = new_sample['messages'][0]['content']
        new_sample['messages'][0]['content'] = f"{system_content}\n\n**特别要求**: 多使用具体案例和数据来支撑观点。"

        return new_sample

# ==================== 主Pipeline ====================

class PodcastDatasetGenerator:
    """播客数据集生成器"""

    def __init__(self,
                 ted_path: str,
                 podcast_path: str,
                 output_train_path: str,
                 output_dev_path: str,
                 target_samples: int = 200,
                 train_split: float = 0.8):

        self.ted_path = ted_path
        self.podcast_path = podcast_path
        self.output_train_path = output_train_path
        self.output_dev_path = output_dev_path
        self.target_samples = target_samples
        self.train_split = train_split

        # 初始化各模块
        self.health_checker = DataHealthChecker()
        self.deduplicator = Deduplicator()
        self.augmentor = SampleAugmentor()

        # 统计信息
        self.stats = {
            'total_loaded': 0,
            'health_passed': 0,
            'health_failed': 0,
            'exact_duplicates': 0,
            'near_duplicates': 0,
            'final_samples': 0,
            'augmented_samples': 0,
            'train_samples': 0,
            'dev_samples': 0,
        }

    def load_data(self) -> List[Dict]:
        """加载所有数据源"""
        print("\n" + "="*60)
        print("步骤1: 加载数据源")
        print("="*60)

        ted_data = load_jsonl(self.ted_path)
        podcast_data = load_jsonl(self.podcast_path)

        all_data = ted_data + podcast_data
        self.stats['total_loaded'] = len(all_data)

        print(f"✓ TED数据: {len(ted_data)} 条")
        print(f"✓ 播客数据: {len(podcast_data)} 条")
        print(f"✓ 总计加载: {len(all_data)} 条")

        return all_data

    def health_check(self, data: List[Dict]) -> List[Dict]:
        """数据体检"""
        print("\n" + "="*60)
        print("步骤2: 数据体检")
        print("="*60)

        passed_samples = []
        failed_count = 0

        for idx, sample in enumerate(data):
            is_valid, issues = self.health_checker.check(sample)

            if is_valid:
                passed_samples.append(sample)
            else:
                failed_count += 1
                if failed_count <= 5:  # 只打印前5个失败案例
                    print(f"\n样本#{idx+1} 未通过体检:")
                    for issue in issues:
                        print(f"  - {issue}")

        self.stats['health_passed'] = len(passed_samples)
        self.stats['health_failed'] = failed_count

        print(f"\n✓ 通过体检: {len(passed_samples)} 条")
        print(f"✗ 未通过体检: {failed_count} 条")
        print(f"✓ 通过率: {len(passed_samples)/len(data)*100:.1f}%")

        return passed_samples

    def deduplicate(self, data: List[Dict]) -> List[Dict]:
        """去重"""
        print("\n" + "="*60)
        print("步骤3: 去重处理")
        print("="*60)

        unique_samples = []
        exact_dup_count = 0
        near_dup_count = 0

        for idx, sample in enumerate(data):
            is_dup, reason = self.deduplicator.is_duplicate(sample)

            if not is_dup:
                unique_samples.append(sample)
            else:
                if 'MD5' in reason:
                    exact_dup_count += 1
                elif 'SimHash' in reason:
                    near_dup_count += 1

                if (exact_dup_count + near_dup_count) <= 5:
                    print(f"样本#{idx+1} 重复: {reason}")

        self.stats['exact_duplicates'] = exact_dup_count
        self.stats['near_duplicates'] = near_dup_count

        print(f"\n✓ 保留样本: {len(unique_samples)} 条")
        print(f"✗ MD5精确重复: {exact_dup_count} 条")
        print(f"✗ SimHash近似重复: {near_dup_count} 条")
        print(f"✓ 去重率: {(exact_dup_count+near_dup_count)/len(data)*100:.1f}%")

        # 打印主题分布
        print("\n主题分布 (Top 10):")
        topic_dist = self.deduplicator.get_topic_distribution()
        sorted_topics = sorted(topic_dist.items(), key=lambda x: x[1], reverse=True)[:10]
        for topic, count in sorted_topics:
            print(f"  {topic}: {count}条")

        return unique_samples

    def augment_samples(self, data: List[Dict]) -> List[Dict]:
        """样本增强"""
        print("\n" + "="*60)
        print("步骤4: 样本增强")
        print("="*60)

        augmented_data = []
        total_variations = 0

        for sample in data:
            # 添加原样本
            augmented_data.append(sample)

            # 生成变体
            variations = self.augmentor.augment(sample)
            augmented_data.extend(variations)
            total_variations += len(variations)

        self.stats['augmented_samples'] = total_variations

        print(f"✓ 原始样本: {len(data)} 条")
        print(f"✓ 生成变体: {total_variations} 条")
        print(f"✓ 增强后总计: {len(augmented_data)} 条")
        print(f"✓ 增强率: {total_variations/len(data)*100:.1f}%")

        return augmented_data

    def split_and_save(self, data: List[Dict]):
        """划分训练集和验证集并保存"""
        print("\n" + "="*60)
        print("步骤5: 划分数据集并保存")
        print("="*60)

        # 随机打乱
        random.shuffle(data)

        # 划分
        split_idx = int(len(data) * self.train_split)
        train_data = data[:split_idx]
        dev_data = data[split_idx:]

        self.stats['train_samples'] = len(train_data)
        self.stats['dev_samples'] = len(dev_data)
        self.stats['final_samples'] = len(data)

        # 保存
        save_jsonl(train_data, self.output_train_path)
        save_jsonl(dev_data, self.output_dev_path)

        print(f"\n✓ 训练集: {len(train_data)} 条 -> {self.output_train_path}")
        print(f"✓ 验证集: {len(dev_data)} 条 -> {self.output_dev_path}")

    def compute_statistics(self, data: List[Dict]):
        """计算详细统计信息"""
        print("\n" + "="*60)
        print("数据统计信息")
        print("="*60)

        lengths = []
        rounds_list = []
        chinese_ratios = []

        for sample in data:
            try:
                assistant_msg = sample['messages'][2]['content']

                # 长度
                char_count = count_chinese_chars(assistant_msg)
                lengths.append(char_count)

                # 轮数
                rounds = count_dialogue_rounds(assistant_msg)
                rounds_list.append(rounds)

                # 中文比例
                total_chars = len(assistant_msg)
                if total_chars > 0:
                    chinese_ratios.append(char_count / total_chars)
            except:
                pass

        if lengths:
            print(f"\n长度统计:")
            print(f"  平均: {sum(lengths)/len(lengths):.0f} 字")
            print(f"  最小: {min(lengths)} 字")
            print(f"  最大: {max(lengths)} 字")
            print(f"  中位数: {sorted(lengths)[len(lengths)//2]} 字")

        if rounds_list:
            print(f"\n对话轮数统计:")
            print(f"  平均: {sum(rounds_list)/len(rounds_list):.1f} 轮")
            print(f"  最小: {min(rounds_list)} 轮")
            print(f"  最大: {max(rounds_list)} 轮")

        if chinese_ratios:
            print(f"\n中文比例统计:")
            print(f"  平均: {sum(chinese_ratios)/len(chinese_ratios)*100:.1f}%")

    def generate(self):
        """执行完整的生成流程"""
        print("\n" + "="*60)
        print("中文播客训练数据生成Pipeline")
        print("="*60)
        print(f"目标样本数: {self.target_samples}")
        print(f"训练/验证比例: {self.train_split:.0%}/{1-self.train_split:.0%}")
        print(f"开始时间: {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}")

        # 1. 加载数据
        all_data = self.load_data()

        # 2. 数据体检
        healthy_data = self.health_check(all_data)

        # 3. 去重
        unique_data = self.deduplicate(healthy_data)

        # 4. 样本增强
        augmented_data = self.augment_samples(unique_data)

        # 5. 限制样本数
        if len(augmented_data) > self.target_samples:
            print(f"\n注意: 数据量({len(augmented_data)})超过目标({self.target_samples}),进行随机采样")
            random.shuffle(augmented_data)
            augmented_data = augmented_data[:self.target_samples]

        # 6. 计算统计
        self.compute_statistics(augmented_data)

        # 7. 划分并保存
        self.split_and_save(augmented_data)

        # 8. 打印总结
        self.print_summary()

    def print_summary(self):
        """打印总结报告"""
        print("\n" + "="*60)
        print("生成完成 - 总结报告")
        print("="*60)

        print(f"\n数据流向:")
        print(f"  1. 原始加载: {self.stats['total_loaded']} 条")
        print(f"  2. 体检通过: {self.stats['health_passed']} 条 (-{self.stats['health_failed']})")
        print(f"  3. 去重后: {self.stats['health_passed'] - self.stats['exact_duplicates'] - self.stats['near_duplicates']} 条 (-{self.stats['exact_duplicates']+self.stats['near_duplicates']})")
        print(f"  4. 增强后: {self.stats['final_samples']} 条 (+{self.stats['augmented_samples']})")
        print(f"  5. 最终输出: {self.stats['final_samples']} 条")
        print(f"     - 训练集: {self.stats['train_samples']} 条")
        print(f"     - 验证集: {self.stats['dev_samples']} 条")

        print(f"\n质量指标:")
        print(f"  ✓ 体检通过率: {self.stats['health_passed']/max(self.stats['total_loaded'],1)*100:.1f}%")
        print(f"  ✓ 去重率: {(self.stats['exact_duplicates']+self.stats['near_duplicates'])/max(self.stats['health_passed'],1)*100:.1f}%")
        print(f"  ✓ 增强率: {self.stats['augmented_samples']/max(self.stats['health_passed']-self.stats['exact_duplicates']-self.stats['near_duplicates'],1)*100:.1f}%")

        print(f"\n完成时间: {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}")
        print("="*60)

# ==================== 主函数 ====================

def main():
    parser = argparse.ArgumentParser(description='生成高质量中文播客训练数据')
    parser.add_argument('--ted_path', type=str,
                        default='/home/xiaodouzi/workspace/Broadcast/hunyuan-broadcast/data/ted_zh/train.jsonl',
                        help='TED数据路径')
    parser.add_argument('--podcast_path', type=str,
                        default='/home/xiaodouzi/workspace/Broadcast/hunyuan-broadcast/data/podcast_full/train.jsonl',
                        help='播客数据路径')
    parser.add_argument('--output_dir', type=str,
                        default='/home/xiaodouzi/workspace/Broadcast/hunyuan-broadcast/data/podcast_sft',
                        help='输出目录')
    parser.add_argument('--target_samples', type=int, default=200,
                        help='目标样本数')
    parser.add_argument('--train_split', type=float, default=0.8,
                        help='训练集比例')
    parser.add_argument('--seed', type=int, default=42,
                        help='随机种子')

    args = parser.parse_args()

    # 设置随机种子
    random.seed(args.seed)

    # 创建输出路径
    output_train_path = os.path.join(args.output_dir, 'Podcast-SFT-zh.jsonl')
    output_dev_path = os.path.join(args.output_dir, 'Podcast-Dev-zh.jsonl')

    # 创建生成器
    generator = PodcastDatasetGenerator(
        ted_path=args.ted_path,
        podcast_path=args.podcast_path,
        output_train_path=output_train_path,
        output_dev_path=output_dev_path,
        target_samples=args.target_samples,
        train_split=args.train_split
    )

    # 执行生成
    generator.generate()

if __name__ == '__main__':
    main()
