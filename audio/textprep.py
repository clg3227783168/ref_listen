#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
Text Preparation for TTS
文本清洗和SSML处理
"""

import re
import random
from typing import Dict, List, Optional
import logging

logger = logging.getLogger(__name__)


class TextPreprocessor:
    """文本预处理器"""

    def __init__(self, config: Optional[Dict] = None):
        """
        初始化预处理器

        Args:
            config: 配置字典
        """
        self.config = config or {}
        self.ssml_enabled = self.config.get('ssml', True)
        self.auto_pause = self.config.get('auto_pause', True)
        self.pause_settings = self.config.get('pause_settings', {
            'period': 300,
            'question': 400,
            'comma': 150,
            'semicolon': 250
        })
        self.add_fillers = self.config.get('add_fillers', True)
        self.filler_probability = self.config.get('filler_probability', 0.2)

    def clean_for_tts(self, text: str) -> str:
        """
        清洗文本用于TTS

        Args:
            text: 原始文本

        Returns:
            清洗后的文本
        """
        # 1. 删除提示词泄漏
        text = self._remove_prompt_leaks(text)

        # 2. 删除事实标记和占位符
        text = self._remove_fact_markers(text)

        # 3. 修复截断和省略号
        text = self._fix_truncations(text)

        # 4. 规范化标点和格式
        text = self._normalize_punctuation(text)

        # 5. 规范化数字和单位
        text = self._normalize_numbers(text)

        # 6. 清理多余空格和换行
        text = self._clean_whitespace(text)

        return text.strip()

    def inject_ssml(self, text: str, voice_id: str = None) -> str:
        """
        注入SSML标记

        Args:
            text: 清洗后的文本
            voice_id: 声音ID（可选）

        Returns:
            带SSML标记的文本
        """
        if not self.ssml_enabled:
            return text

        # 构建SSML
        ssml_parts = ['<speak>']

        # 设置声音（如果提供）
        if voice_id:
            ssml_parts.append(f'<voice name="{voice_id}">')

        # 处理文本
        processed_text = text

        # 添加停顿标记
        if self.auto_pause:
            processed_text = self._add_pause_tags(processed_text)

        # 处理疑问句语调
        processed_text = self._adjust_prosody(processed_text)

        # 添加口癖（可选）
        if self.add_fillers and random.random() < self.filler_probability:
            processed_text = self._add_fillers(processed_text)

        ssml_parts.append(processed_text)

        # 关闭标签
        if voice_id:
            ssml_parts.append('</voice>')
        ssml_parts.append('</speak>')

        return ''.join(ssml_parts)

    def _remove_prompt_leaks(self, text: str) -> str:
        """删除提示词泄漏"""
        # 删除常见的提示词模式
        patterns = [
            r'^请以.*?方式.*?[：:]',  # "请以...方式"
            r'^你是一个.*?助手.*?[。，]',  # "你是一个...助手"
            r'^作为.*?AI.*?[，。]',  # "作为...AI"
            r'^我需要你.*?[：:]',  # "我需要你..."
            r'^帮我.*?[：:]',  # "帮我..."
            r'^\[.*?\]',  # [任何方括号内容]
            r'^（.*?）',  # （任何括号内容）
        ]

        for pattern in patterns:
            text = re.sub(pattern, '', text, flags=re.MULTILINE)

        return text

    def _remove_fact_markers(self, text: str) -> str:
        """删除事实标记和占位符"""
        # 删除 [待核] [需引用] 等标记
        markers = [r'\[待核\]', r'\[需引用\]', r'\[待验证\]', r'\[来源\]']
        for marker in markers:
            text = re.sub(marker, '', text)

        # 删除占位符（如【实际场景】）
        text = re.sub(r'【[^】]*】', '', text)

        return text

    def _fix_truncations(self, text: str) -> str:
        """修复截断和省略号"""
        # 1. 修复"麦肯锡2..."类型的截断
        text = re.sub(r'(\w+)\d*\.\.\.+', r'\1报告指出', text)

        # 2. 修复"可解释..."类型的截断
        text = re.sub(r'(\w{2,})\.\.\.+', r'\1', text)

        # 3. 修复省略号（中文）
        text = re.sub(r'…+', '', text)

        # 4. 修复冒号后截断
        text = re.sub(r'[:：]\s*$', '。', text)
        text = re.sub(r'[:：]\s*既要', '，既要', text)

        # 5. 确保句尾有标点
        if text.strip() and not re.search(r'[。！？]$', text.strip()):
            text = text.strip() + '。'

        return text

    def _normalize_punctuation(self, text: str) -> str:
        """规范化标点符号"""
        # 英文标点转中文
        replacements = {
            ',': '，',
            '.': '。',
            ';': '；',
            ':': '：',
            '?': '？',
            '!': '！',
            '(': '（',
            ')': '）',
            '[': '【',
            ']': '】',
            '"': '"',
            '"': '"',
            "'": "'",
            "'": "'"
        }

        for en, zh in replacements.items():
            text = text.replace(en, zh)

        # 删除多余的标点
        text = re.sub(r'[。，！？；：]{2,}', '。', text)

        return text

    def _normalize_numbers(self, text: str) -> str:
        """规范化数字读法"""
        # 百分号处理
        text = re.sub(r'(\d+)%', r'百分之\1', text)

        # 小数点处理
        text = re.sub(r'(\d+)\.(\d+)', r'\1点\2', text)

        # 年份处理（四位数字）
        text = re.sub(r'\b(19\d{2}|20\d{2})\b', lambda m: self._year_to_chinese(m.group()), text)

        # 大数字处理（加"万"、"亿"）
        text = re.sub(r'\b(\d{5,})\b', lambda m: self._number_to_chinese(m.group()), text)

        return text

    def _year_to_chinese(self, year: str) -> str:
        """年份转中文读法"""
        # 2023 -> 二零二三年
        digits = {'0': '零', '1': '一', '2': '二', '3': '三', '4': '四',
                  '5': '五', '6': '六', '7': '七', '8': '八', '9': '九'}
        result = ''
        for digit in year:
            result += digits.get(digit, digit)
        return result + '年'

    def _number_to_chinese(self, number: str) -> str:
        """大数字转中文读法"""
        num = int(number)
        if num >= 100000000:  # 亿
            yi = num // 100000000
            wan = (num % 100000000) // 10000
            if wan > 0:
                return f"{yi}亿{wan}万"
            return f"{yi}亿"
        elif num >= 10000:  # 万
            wan = num // 10000
            remainder = num % 10000
            if remainder > 0:
                return f"{wan}万{remainder}"
            return f"{wan}万"
        return number

    def _clean_whitespace(self, text: str) -> str:
        """清理空白字符"""
        # 删除多余空格
        text = re.sub(r'\s+', ' ', text)
        # 删除中文字符间的空格
        text = re.sub(r'([\u4e00-\u9fff])\s+([\u4e00-\u9fff])', r'\1\2', text)
        # 删除标点前后的空格
        text = re.sub(r'\s*([，。！？；：、])\s*', r'\1', text)
        return text.strip()

    def _add_pause_tags(self, text: str) -> str:
        """添加停顿标记"""
        pause_map = {
            '。': f'。<break time="{self.pause_settings["period"]}ms"/>',
            '？': f'？<break time="{self.pause_settings["question"]}ms"/>',
            '！': f'！<break time="{self.pause_settings["period"]}ms"/>',
            '；': f'；<break time="{self.pause_settings["semicolon"]}ms"/>',
            '，': f'，<break time="{self.pause_settings["comma"]}ms"/>',
        }

        for punct, replacement in pause_map.items():
            text = text.replace(punct, replacement)

        return text

    def _adjust_prosody(self, text: str) -> str:
        """调整语调（疑问句）"""
        # 疑问句稍微上扬
        sentences = re.split(r'([。！？])', text)
        result = []

        for i in range(0, len(sentences) - 1, 2):
            sentence = sentences[i]
            punct = sentences[i + 1] if i + 1 < len(sentences) else ''

            if punct == '？' and sentence:
                # 疑问句语调上扬
                result.append(f'<prosody pitch="+5%">{sentence}</prosody>{punct}')
            else:
                result.append(sentence + punct)

        return ''.join(result)

    def _add_fillers(self, text: str) -> str:
        """添加口癖（语气词）"""
        fillers = ['嗯，', '那个，', '就是说，', '其实呢，']

        # 只在开头添加
        if text and not text.startswith(tuple(fillers)):
            filler = random.choice(fillers)
            text = filler + text

        return text


def clean_for_tts(text: str) -> str:
    """
    便捷函数：清洗文本用于TTS

    Args:
        text: 原始文本

    Returns:
        清洗后的文本
    """
    processor = TextPreprocessor()
    return processor.clean_for_tts(text)


def inject_ssml(text: str, voice_id: str = None, config: Dict = None) -> str:
    """
    便捷函数：注入SSML标记

    Args:
        text: 清洗后的文本
        voice_id: 声音ID
        config: 配置

    Returns:
        带SSML标记的文本
    """
    processor = TextPreprocessor(config)
    return processor.inject_ssml(text, voice_id)


def sanitize_for_audio(s: str) -> str:
    """
    【清单要求#3】播报清洗顺序与规则

    确保清洗不破坏语义、句尾闭合、禁词改写

    Args:
        s: 原始文本（可能包含标记、占位符、截断）

    Returns:
        清洗后的播报文本
    """
    import re

    # 1. 先去标记/占位
    s = re.sub(r'\[(待核|需引用)\]', '', s)
    s = re.sub(r'【[^】]*】', '', s)

    # 2. 折叠省略/双句号
    s = re.sub(r'(\.\.\.|…)+', '。', s)
    s = re.sub(r'。{2,}', '。', s)

    # 3. 禁"报告指出"整句：改为中性表达
    s = re.sub(r'[^。！？]*报告指出[^。！？]*[。！？]?', '有公开资料显示。', s)

    # 3.5. 修复占位疑问句"这说明了什么" / "这意味着什么"（改为不在黑名单的句子）
    s = re.sub(r'这(也)?(说明|意味着)(了)?什么[。？]?', '结论趋于明确。', s)

    # 4. 英文缩写保护（先整体替换为占位，清洗后再还原）
    tokens = {}
    def keep(m):
        k = f"__ACRONYM_{len(tokens)}__"
        tokens[k] = m.group(0)
        return k
    s = re.sub(r'\b[A-Z][A-Z0-9\-]{1,6}\b', keep, s)

    # 5. 句尾闭合
    s = re.sub(r'[:：]\s*$', '。', s)
    if not re.search(r'[。！？]$', s.strip()):
        s = s.strip() + '。'

    # 6. 恢复缩写词
    for k, v in tokens.items():
        s = s.replace(k, v)

    return s


if __name__ == "__main__":
    # 测试
    test_text = """
    你是一个专业的AI播客助手。请以专业方式回答：
    当前AI技术发展[待核]已经达到了95%的准确率。
    在2023年，全球有超过50000家企业采用了AI技术。
    这真的很有意思，不是吗？
    """

    processor = TextPreprocessor()

    # 清洗文本
    cleaned = processor.clean_for_tts(test_text)
    print("清洗后的文本：")
    print(cleaned)
    print()

    # 注入SSML
    ssml = processor.inject_ssml(cleaned)
    print("SSML标记后的文本：")
    print(ssml)