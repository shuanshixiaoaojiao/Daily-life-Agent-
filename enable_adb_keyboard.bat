@echo off
REM 启用 ADB Keyboard 输入法
REM 如果 ADB Keyboard 已安装但未启用，运行此脚本

echo ============================================================
echo 启用 ADB Keyboard
echo ============================================================
echo.

echo 正在启用 ADB Keyboard...
adb shell ime enable com.android.adbkeyboard/.AdbIME

if %ERRORLEVEL% EQU 0 (
    echo.
    echo [OK] ADB Keyboard 已成功启用！
    echo.
    echo 验证启用的输入法:
    adb shell ime list -s
    echo.
    echo 现在可以运行 AutoGLM 了。
) else (
    echo.
    echo [X] 启用失败，请检查:
    echo     1. 设备是否已连接 (运行 adb devices 检查)
    echo     2. ADB Keyboard 是否已安装
    echo     3. 如果未安装，请先安装: adb install ADBKeyboard.apk
)

echo.
pause




