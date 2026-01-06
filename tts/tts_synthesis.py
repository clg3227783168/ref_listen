#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""
腾讯云TTS播客合成脚本
将JSON格式的播客对话转换为MP3音频
"""

import base64
import json
import os
import time
import uuid
import re
import io
import sys
from typing import List, Tuple
from pydub import AudioSegment

from tencentcloud.common import credential
from tencentcloud.common.profile.client_profile import ClientProfile
from tencentcloud.common.profile.http_profile import HttpProfile
from tencentcloud.common.exception.tencent_cloud_sdk_exception import TencentCloudSDKException
from tencentcloud.tts.v20190823 import tts_client, models

# 1) 配置密钥
# 临时测试用 - 测试完成后请删除硬编码的密钥！
SECRET_ID = "YOUR_SECRET_ID"
SECRET_KEY = "YOUR_SECRET_KEY"

# 也可以从环境变量读取（生产环境推荐）
# SECRET_ID = os.getenv("TENCENTCLOUD_SECRET_ID")
# SECRET_KEY = os.getenv("TENCENTCLOUD_SECRET_KEY")

if not SECRET_ID or not SECRET_KEY:
    print("错误：请配置腾讯云密钥")
    sys.exit(1)

# 2) 说话人 → 音色ID配置
# 可选音色列表：https://cloud.tencent.com/document/product/1073/92668
VOICE_CONFIG = {
    "host": {
        "voice_type": 602005,  # 专业梓欣（女声，超自然大模型，专业聊天）
        "name": "专业梓欣",
        "speed": 0,            # 标准语速 1.0x
        "volume": 0,           # 音量 -10到10
        "segment_rate": 1      # 按标点断句
    },
    "guest": {
        "voice_type": 603005,  # 知心大林（男声，超自然大模型，聊天男声）
        "name": "知心大林",
        "speed": 0,            # 标准语速 1.0x
        "volume": 0,
        "segment_rate": 1      # 按标点断句
    }
}

# 3) 音频参数配置
AUDIO_CONFIG = {
    "sample_rate": 24000,       # 采样率：24k高质量
    "codec": "mp3",              # 编码格式：mp3/wav
    "bitrate": "192k",           # 导出比特率
    "silence_between": 350,      # 句间停顿（毫秒）
    "silence_speaker_switch": 400,  # 说话人切换停顿（毫秒）
    "silence_segment": 650,      # 段落停顿（毫秒）
    "silence_opening": 500,      # 开场停顿（毫秒）
    "fade_in": 15,              # 淡入时长（毫秒）
    "fade_out": 15              # 淡出时长（毫秒）
}

class PodcastTTS:
    def __init__(self):
        """初始化TTS客户端"""
        try:
            cred = credential.Credential(SECRET_ID, SECRET_KEY)
            httpProfile = HttpProfile(endpoint="tts.tencentcloudapi.com")
            clientProfile = ClientProfile(httpProfile=httpProfile)
            self.client = tts_client.TtsClient(cred, "", clientProfile)
            print("✓ TTS客户端初始化成功")
        except Exception as e:
            print(f"✗ TTS客户端初始化失败: {e}")
            sys.exit(1)

    def clean_text(self, text: str) -> str:
        """清理文本中的特殊字符"""
        # 去掉markdown粗体等标记
        text = re.sub(r"\*+", "", text)
        # 去掉多余空白
        text = re.sub(r"\s+", " ", text)
        return text.strip()

    def split_text(self, text: str, limit: int = 150) -> List[str]:
        """
        智能分句，确保每段不超过150字（基础合成限制）
        按标点优先切分，保持语义完整
        """
        # 按句子标点切分
        sentences = re.split(r'(?<=[。！？；!?])', text)

        chunks = []
        current_chunk = ""

        for sent in sentences:
            if not sent:
                continue

            # 如果单句超长，需要进一步切分
            if len(sent) > limit:
                # 按逗号再分
                parts = re.split(r'(?<=[，,])', sent)
                for part in parts:
                    if len(current_chunk) + len(part) <= limit:
                        current_chunk += part
                    else:
                        if current_chunk:
                            chunks.append(current_chunk)
                        # 如果单个part还是超长，硬切
                        if len(part) > limit:
                            while len(part) > limit:
                                chunks.append(part[:limit])
                                part = part[limit:]
                        current_chunk = part
            else:
                if len(current_chunk) + len(sent) <= limit:
                    current_chunk += sent
                else:
                    if current_chunk:
                        chunks.append(current_chunk)
                    current_chunk = sent

        if current_chunk:
            chunks.append(current_chunk)

        return chunks

    def synthesize_text(self, text: str, speaker: str = "host") -> AudioSegment:
        """
        合成单段文本到音频
        """
        config = VOICE_CONFIG.get(speaker, VOICE_CONFIG["host"])

        try:
            req = models.TextToVoiceRequest()
            req.Text = text
            req.SessionId = f"sess-{uuid.uuid4().hex[:12]}"
            req.VoiceType = config["voice_type"]
            req.SampleRate = AUDIO_CONFIG["sample_rate"]
            req.Codec = AUDIO_CONFIG["codec"]
            req.Speed = config["speed"]
            req.Volume = config["volume"]
            req.SegmentRate = config.get("segment_rate", 0)  # 按标点断句

            # 调用API
            resp = self.client.TextToVoice(req)

            # 解码音频
            audio_b64 = resp.Audio
            raw_audio = base64.b64decode(audio_b64)

            # 转换为AudioSegment
            audio_segment = AudioSegment.from_file(
                io.BytesIO(raw_audio),
                format=AUDIO_CONFIG["codec"]
            )

            # 添加淡入淡出效果
            fade_in_ms = AUDIO_CONFIG.get("fade_in", 15)
            fade_out_ms = AUDIO_CONFIG.get("fade_out", 15)

            # 只在音频足够长时添加淡入淡出
            if len(audio_segment) > fade_in_ms + fade_out_ms:
                audio_segment = audio_segment.fade_in(fade_in_ms).fade_out(fade_out_ms)

            return audio_segment

        except TencentCloudSDKException as e:
            print(f"✗ TTS合成失败: {e}")
            # 返回静音片段避免中断
            return AudioSegment.silent(duration=1000)

    def process_podcast(self, json_path: str, output_path: str = None) -> str:
        """
        处理完整的播客JSON到音频文件
        """
        print(f"\n开始处理: {json_path}")

        # 读取JSON
        with open(json_path, "r", encoding="utf-8") as f:
            data = json.load(f)

        podcast_title = data.get("episodeTitle", "podcast")
        print(f"播客标题: {podcast_title}")
        print(f"主持人: {data.get('host', '未知')}")
        print(f"嘉宾: {', '.join(data.get('guests', ['未知']))}")

        # 初始化音频（开场停顿）
        final_audio = AudioSegment.silent(duration=AUDIO_CONFIG["silence_opening"])

        total_lines = sum(len(seg["transcript"]) for seg in data["segments"])
        processed_lines = 0

        # 遍历所有段落
        last_speaker = None
        for seg_idx, segment in enumerate(data["segments"], 1):
            print(f"\n处理第{seg_idx}段: {segment.get('segmentTitle', '')}")

            # 遍历对话
            for turn_idx, turn in enumerate(segment["transcript"]):
                speaker = turn["speaker"].lower()
                line = self.clean_text(turn["line"])

                # 显示进度
                processed_lines += 1
                progress = processed_lines / total_lines * 100
                print(f"  [{progress:5.1f}%] {speaker:5s}: {line[:30]}...")

                # 分句处理（避免超过150字限制）
                chunks = self.split_text(line, limit=150)

                for chunk in chunks:
                    # 合成音频
                    audio_piece = self.synthesize_text(chunk, speaker)
                    final_audio += audio_piece

                    # API限流保护（每秒最多20次请求）
                    time.sleep(0.05)

                # 根据说话人是否切换决定停顿时长
                if turn_idx < len(segment["transcript"]) - 1:  # 不是段落最后一句
                    next_speaker = segment["transcript"][turn_idx + 1]["speaker"].lower()
                    if speaker != next_speaker:
                        # 说话人切换，使用更长的停顿
                        final_audio += AudioSegment.silent(duration=AUDIO_CONFIG["silence_speaker_switch"])
                    else:
                        # 同一说话人，普通句间停顿
                        final_audio += AudioSegment.silent(duration=AUDIO_CONFIG["silence_between"])

                last_speaker = speaker

            # 段落间停顿
            final_audio += AudioSegment.silent(duration=AUDIO_CONFIG["silence_segment"])

        # 导出文件
        if not output_path:
            output_path = f"tts/audio/{podcast_title}.mp3"

        # 确保目录存在
        os.makedirs(os.path.dirname(output_path), exist_ok=True)

        # 导出MP3
        final_audio.export(
            output_path,
            format="mp3",
            bitrate=AUDIO_CONFIG["bitrate"]
        )

        # 计算时长
        duration_seconds = len(final_audio) / 1000
        duration_min = int(duration_seconds // 60)
        duration_sec = int(duration_seconds % 60)

        print(f"\n✓ 合成完成!")
        print(f"  文件: {output_path}")
        print(f"  时长: {duration_min}分{duration_sec}秒")
        print(f"  大小: {os.path.getsize(output_path) / 1024 / 1024:.2f} MB")

        return output_path


def main():
    """主函数"""
    if len(sys.argv) < 2:
        # 默认使用最新的测试文件
        json_file = "out/test_claude_衣服穿搭技巧.json"
        print(f"使用默认测试文件: {json_file}")
    else:
        json_file = sys.argv[1]

    if not os.path.exists(json_file):
        print(f"错误：文件不存在 - {json_file}")
        sys.exit(1)

    # 创建TTS处理器
    tts = PodcastTTS()

    # 处理播客
    output_file = tts.process_podcast(json_file)

    print(f"\n播客音频已生成: {output_file}")
    print("可以使用播放器试听效果")


if __name__ == "__main__":
    main()