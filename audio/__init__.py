#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
Audio Package
音频处理模块
"""

from .textprep import (
    TextPreprocessor,
    clean_for_tts,
    inject_ssml
)

__all__ = [
    'TextPreprocessor',
    'clean_for_tts',
    'inject_ssml'
]

__version__ = '1.0.0'