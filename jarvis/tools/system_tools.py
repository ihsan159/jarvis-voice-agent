"""Computer tools. Anything that changes the computer requires explicit confirmation."""

from __future__ import annotations

import os
import platform
import shlex
import subprocess
import webbrowser
from datetime import datetime
from typing import Callable
from urllib.parse import urlparse

from jarvis.tools.base import Tool, schema


def default_launcher(command: str) -> None:
    if platform.system() == "Windows":
        # shell=False; Windows resolves notepad.exe / calc.exe / code via PATH.
        subprocess.Popen(command, shell=False)  # noqa: S603
    else:
        subprocess.Popen(shlex.split(command))  # noqa: S603


def system_tools(
    app_allowlist: dict[str, str],
    launcher: Callable[[str], None] = default_launcher,
    url_opener: Callable[[str], object] = webbrowser.open,
) -> list[Tool]:
    def get_datetime() -> str:
        return datetime.now().astimezone().strftime("%A %d %B %Y, %H:%M %Z")

    def get_system_info() -> str:
        return (
            f"{platform.system()} {platform.release()} ({platform.machine()}), "
            f"Python {platform.python_version()}, {os.cpu_count()} CPU threads"
        )

    def open_url(url: str) -> str:
        if urlparse(url).scheme not in {"http", "https"}:
            raise ValueError("only http(s) URLs can be opened")
        url_opener(url)
        return f"Opened {url} in the browser."

    def open_application(name: str) -> str:
        cmd = app_allowlist.get(name.strip().lower())
        if not cmd:
            raise ValueError(
                f"'{name}' is not in the allowlist. Allowed: {', '.join(sorted(app_allowlist)) or 'none'}"
            )
        launcher(cmd)
        return f"Launched {name}."

    return [
        Tool("get_datetime", "Get the current local date and time.", schema({}), get_datetime),
        Tool("get_system_info", "Get basic info about this computer.", schema({}), get_system_info),
        Tool(
            "open_url",
            "Open a web page in the user's default browser.",
            schema({"url": {"type": "string"}}),
            open_url,
            requires_confirmation=True,
            describe=lambda a: f"open {a.get('url')} in your browser",
        ),
        Tool(
            "open_application",
            "Launch a desktop application from the allowlist. Allowed names: "
            + (", ".join(sorted(app_allowlist)) or "none"),
            schema({"name": {"type": "string"}}),
            open_application,
            requires_confirmation=True,
            describe=lambda a: f"launch the application '{a.get('name')}'",
        ),
    ]
