# 下载真正的 ADB Keyboard APK（避免保存成网页）
# 请在本项目目录运行: .\download_adb_keyboard.ps1

$outPath = Join-Path $PSScriptRoot "ADBKeyboard.apk"
$minSize = 15000  # 真实 APK 至少约 15KB

$urls = @(
    "https://raw.githubusercontent.com/senzhk/ADBKeyBoard/master/ADBKeyboard.apk",
    "https://github.com/senzhk/ADBKeyBoard/raw/master/ADBKeyboard.apk"
)

foreach ($url in $urls) {
    Write-Host "正在尝试: $url" -ForegroundColor Cyan
    try {
        Invoke-WebRequest -Uri $url -OutFile $outPath -UseBasicParsing -MaximumRedirection 5
        $len = (Get-Item $outPath).Length
        $head = [System.IO.File]::ReadAllBytes($outPath) | Select-Object -First 4
        # APK 是 ZIP，开头为 PK (0x50 0x4B)
        if ($len -gt $minSize -and $head[0] -eq 0x50 -and $head[1] -eq 0x4B) {
            Write-Host "下载成功，大小: $len 字节" -ForegroundColor Green
            Write-Host "请执行: adb install ADBKeyboard.apk" -ForegroundColor Yellow
            exit 0
        }
        Write-Host "下载到的不是有效 APK（可能是网页），大小: $len" -ForegroundColor Yellow
    } catch {
        Write-Host "失败: $_" -ForegroundColor Red
    }
}

Write-Host ""
Write-Host "自动下载未成功，请手动操作:" -ForegroundColor Yellow
Write-Host "1. 打开 https://github.com/senzhk/ADBKeyBoard" -ForegroundColor White
Write-Host "2. 点击 ADBKeyboard.apk 文件" -ForegroundColor White
Write-Host "3. 在文件页面点击右侧 'Download' 按钮（不要用链接另存为）" -ForegroundColor White
Write-Host "4. 将下载的文件放到本目录并执行: adb install ADBKeyboard.apk" -ForegroundColor White
exit 1
