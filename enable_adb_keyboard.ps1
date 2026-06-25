# 启用 ADB Keyboard 输入法
# 如果 ADB Keyboard 已安装但未启用，运行此脚本

Write-Host "============================================================" -ForegroundColor Cyan
Write-Host "启用 ADB Keyboard" -ForegroundColor Cyan
Write-Host "============================================================" -ForegroundColor Cyan
Write-Host ""

Write-Host "正在启用 ADB Keyboard..." -ForegroundColor Yellow
$result = adb shell ime enable com.android.adbkeyboard/.AdbIME

if ($LASTEXITCODE -eq 0) {
    Write-Host ""
    Write-Host "[OK] ADB Keyboard 已成功启用！" -ForegroundColor Green
    Write-Host ""
    Write-Host "验证启用的输入法:" -ForegroundColor Cyan
    adb shell ime list -s
    Write-Host ""
    Write-Host "现在可以运行 AutoGLM 了。" -ForegroundColor Green
} else {
    Write-Host ""
    Write-Host "[X] 启用失败，请检查:" -ForegroundColor Red
    Write-Host "    1. 设备是否已连接 (运行 adb devices 检查)" -ForegroundColor Yellow
    Write-Host "    2. ADB Keyboard 是否已安装" -ForegroundColor Yellow
    Write-Host "    3. 如果未安装，请先安装: adb install ADBKeyboard.apk" -ForegroundColor Yellow
}

Write-Host ""




