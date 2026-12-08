# Install inkcpp as INK's model server: the engine is copied in as inkcpp-server.exe and ~/.ink/config.json gets
# qwen_exe pointing at it. INK starts it with the server flags and manages it by the process name inkcpp-server.exe.
# usage: install-ink.ps1
$ErrorActionPreference = "Stop"
$cfg = Join-Path $env:USERPROFILE ".ink\config.json"
$dir = Join-Path $env:USERPROFILE ".ink\bin\inkcpp"
$exe = Join-Path $dir "inkcpp-server.exe"
$src = Join-Path $PSScriptRoot "..\target\release\inkcpp.exe"

$conf = @{}
if (Test-Path $cfg) {
    Copy-Item $cfg "$cfg.bak-inkcpp" -Force
    $raw = (Get-Content $cfg -Raw -Encoding UTF8).TrimStart([char]0xFEFF) | ConvertFrom-Json
    foreach ($p in $raw.PSObject.Properties) { $conf[$p.Name] = $p.Value }
}
# stop a running model server so the new one can start (INK restarts it on demand)
Get-CimInstance Win32_Process | Where-Object { $_.Name -eq "inkcpp-server.exe" -and $_.CommandLine -match "18670" } |
    ForEach-Object { Stop-Process -Id $_.ProcessId -Force; Wait-Process -Id $_.ProcessId -Timeout 30 -ErrorAction SilentlyContinue }
Start-Sleep -Milliseconds 500

New-Item -ItemType Directory -Force $dir | Out-Null
# a stopped server can hold its image for a moment after it exits
for ($i = 0; $i -lt 40; $i++) {
    try { Copy-Item $src $exe -Force -ErrorAction Stop; break } catch { Start-Sleep -Milliseconds 500 }
    if ($i -eq 39) { throw "could not replace $exe (still in use)" }
}
$conf["qwen_exe"] = $exe
"installed: $exe"
# UTF-8 without a byte-order mark: INK reads it with Python's json, which rejects a BOM
[System.IO.File]::WriteAllText($cfg, ($conf | ConvertTo-Json -Depth 8), (New-Object System.Text.UTF8Encoding $false))
"config: $cfg"
