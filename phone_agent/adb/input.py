"""Input utilities for Android device text input."""

import base64
import subprocess
import sys
from typing import Optional

ADB_KEYBOARD_IME = "com.android.adbkeyboard/.AdbIME"


def _run_adb(adb_prefix: list, args: list, check: bool = False) -> subprocess.CompletedProcess:
    """
    Run an ADB command and return the result.
    
    Args:
        adb_prefix: ADB command prefix (e.g., ["adb", "-s", "device_id"]).
        args: Command arguments.
        check: Whether to check for command success.
        
    Returns:
        subprocess.CompletedProcess object.
    """
    cmd = adb_prefix + args
    return subprocess.run(cmd, capture_output=True, text=True, check=check)


def type_text(text: str, device_id: str | None = None) -> None:
    """
    Type text into the currently focused input field using ADB Keyboard.

    Args:
        text: The text to type.
        device_id: Optional ADB device ID for multi-device setups.

    Note:
        Requires ADB Keyboard to be installed on the device.
        See: https://github.com/nicnocquee/AdbKeyboard
    """
    adb_prefix = _get_adb_prefix(device_id)
    encoded_text = base64.b64encode(text.encode("utf-8")).decode("utf-8")

    _run_adb(
        adb_prefix,
        [
            "shell",
            "am",
            "broadcast",
            "-a",
            "ADB_INPUT_B64",
            "--es",
            "msg",
            encoded_text,
        ],
    )


def clear_text(device_id: str | None = None) -> None:
    """
    Clear text in the currently focused input field.

    Args:
        device_id: Optional ADB device ID for multi-device setups.
    """
    adb_prefix = _get_adb_prefix(device_id)

    _run_adb(adb_prefix, ["shell", "am", "broadcast", "-a", "ADB_CLEAR_TEXT"])


def is_adb_keyboard_enabled(device_id: str | None = None) -> bool:
    """Check if ADB Keyboard is in the enabled IME list (required for switching)."""
    adb_prefix = _get_adb_prefix(device_id)
    result = _run_adb(adb_prefix, ["shell", "ime", "list", "-s"])
    ime_list = (result.stdout or "") + (result.stderr or "")
    return ADB_KEYBOARD_IME in ime_list


def detect_and_set_adb_keyboard(device_id: str | None = None) -> str:
    """
    Detect current keyboard and switch to ADB Keyboard if needed.

    Args:
        device_id: Optional ADB device ID for multi-device setups.

    Returns:
        The original keyboard IME identifier for later restoration.
    """
    adb_prefix = _get_adb_prefix(device_id)

    # Check if ADB Keyboard is enabled (in virtual keyboards list)
    if not is_adb_keyboard_enabled(device_id):
        print(
            "[ADB 输入] 虚拟键盘不可用: 未检测到已启用的 ADB Keyboard。"
            "请在手机上: 设置 → 系统 → 语言和输入法 → 虚拟键盘 → 管理键盘 → 启用 ADB Keyboard，"
            "或运行项目中的 enable_adb_keyboard.ps1 / enable_adb_keyboard.bat",
            file=sys.stderr,
        )

    # Get current IME
    result = _run_adb(adb_prefix, ["shell", "settings", "get", "secure", "default_input_method"])
    current_ime = (result.stdout or "") + (result.stderr or "")
    current_ime = current_ime.strip()

    # Switch to ADB Keyboard if not already set
    if ADB_KEYBOARD_IME not in current_ime:
        _run_adb(adb_prefix, ["shell", "ime", "set", ADB_KEYBOARD_IME], check=True)
        # Verify switch succeeded
        result2 = _run_adb(adb_prefix, ["shell", "settings", "get", "secure", "default_input_method"])
        new_ime = ((result2.stdout or "") + (result2.stderr or "")).strip()
        if ADB_KEYBOARD_IME not in new_ime:
            print(
                f"[ADB 输入] 切换输入法失败，当前仍为: {new_ime or '(空)'}。请确认已在虚拟键盘中启用 ADB Keyboard。",
                file=sys.stderr,
            )

    # Warm up the keyboard
    type_text("", device_id)

    return current_ime


def restore_keyboard(ime: str, device_id: str | None = None) -> None:
    """
    Restore the original keyboard IME.

    Args:
        ime: The IME identifier to restore.
        device_id: Optional ADB device ID for multi-device setups.
    """
    adb_prefix = _get_adb_prefix(device_id)

    _run_adb(adb_prefix, ["shell", "ime", "set", ime], check=True)


def _get_adb_prefix(device_id: str | None) -> list:
    """Get ADB command prefix with optional device specifier."""
    if device_id:
        return ["adb", "-s", device_id]
    return ["adb"]
