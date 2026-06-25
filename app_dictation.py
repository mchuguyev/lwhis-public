#!/usr/bin/env python3
"""Dictation-only entrypoint for the LWhis split migration."""

from dictation_app import run_app
from app_mode import APP_MODE_DICTATION


if __name__ == "__main__":
    run_app(mode=APP_MODE_DICTATION)
