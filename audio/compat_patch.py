#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
Python 3.13 Compatibility Patch
audioop-lts package provides audioop module for Python 3.13+
No additional patching needed - just ensure audioop-lts is installed
"""

# The audioop-lts package installs as 'audioop' module
# So pydub will automatically find it if audioop-lts is installed
# This file exists for documentation purposes and future compatibility checks

import sys

if sys.version_info >= (3, 13):
    try:
        import audioop
        # Success - audioop-lts is installed
    except ImportError:
        print("Error: audioop-lts not installed. Please run: pip install audioop-lts")
        raise
