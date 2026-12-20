param(
    [int]$Count = 8,
    [int]$BasePort = 12346,
    [int]$Cols = 4,
    [int]$WinW = 800,
    [int]$WinH = 600
)

$ErrorActionPreference = "Stop"
$RepoRoot = Split-Path -Parent $PSScriptRoot
$ExePath = Join-Path $RepoRoot "Balatro.exe"
$ModSrcDir = Join-Path $RepoRoot "balatro_ai\mod"
$ModDstDir = Join-Path $env:APPDATA "Balatro\Mods\BalatroAIBridge"

if (-not (Test-Path $ExePath)) {
    throw "Balatro.exe not found at $ExePath"
}

if (Test-Path $ModSrcDir) {
    New-Item -ItemType Directory -Force -Path $ModDstDir | Out-Null
    foreach ($fn in @("bot_bridge.lua", "lovely.toml", "json.lua")) {
        $s = Join-Path $ModSrcDir $fn
        if (Test-Path $s) {
            Copy-Item -Path $s -Destination (Join-Path $ModDstDir $fn) -Force
        }
    }
    Write-Host "[SYNC] Updated BalatroAIBridge (bot_bridge.lua + lovely.toml) -> $ModDstDir" -ForegroundColor Cyan
}

Add-Type @"
using System;
using System.Runtime.InteropServices;
public class ClusterWin {
    [StructLayout(LayoutKind.Sequential)]
    public struct RECT { public int Left; public int Top; public int Right; public int Bottom; }
    [DllImport("user32.dll")] public static extern bool SetProcessDPIAware();
    [DllImport("user32.dll")] public static extern bool GetWindowRect(IntPtr hWnd, out RECT lpRect);
}
"@
[ClusterWin]::SetProcessDPIAware() | Out-Null
Add-Type -AssemblyName System.Windows.Forms

$Area = [System.Windows.Forms.Screen]::PrimaryScreen.WorkingArea
$Rows = [int][Math]::Ceiling([double]$Count / [double]$Cols)
$EffW = [Math]::Max(360, [Math]::Min($WinW, [int][Math]::Floor($Area.Width / $Cols) - 16))
$EffH = [Math]::Max(240, [Math]::Min($WinH, [int][Math]::Floor($Area.Height / $Rows) - 40))
$StepX = $EffW + 16
$StepY = $EffH + 40

Write-Host "[LAYOUT] Desktop WorkingArea=$($Area.Width)x$($Area.Height) -> Tiling $Count windows ($($Cols)x$($Rows)) at $($EffW)x$($EffH) each" -ForegroundColor Cyan

function Test-BridgePort([int]$Port, [int]$ExpectedWorkerId = 0) {
    try {
        $tcp = New-Object System.Net.Sockets.TcpClient
        $iar = $tcp.BeginConnect("127.0.0.1", $Port, $null, $null)
        if (-not $iar.AsyncWaitHandle.WaitOne(250, $false)) {
            $tcp.Close()
            return $false
        }
        $tcp.EndConnect($iar)
        $stream = $tcp.GetStream()
        $stream.ReadTimeout = 500
        $stream.WriteTimeout = 500
        $writer = New-Object System.IO.StreamWriter($stream)
        $reader = New-Object System.IO.StreamReader($stream)
        $writer.WriteLine('{"action":"ping"}')
        $writer.Flush()
        $line = $reader.ReadLine()
        $tcp.Close()
        if ($null -eq $line -or (-not $line.Contains('"ok":true'))) {
            return $false
        }
        if ($ExpectedWorkerId -gt 0 -and (-not $line.Contains("""worker_id"":$ExpectedWorkerId"))) {
            return $false
        }
        return $true
    } catch {
        return $false
    }
}

# Close any legacy non-cluster Balatro instance or oversized old workers when re-running
$ExistingProcs = Get-Process -Name "Balatro" -ErrorAction SilentlyContinue
foreach ($ep in $ExistingProcs) {
    $needClose = $false
    if ($ep.MainWindowTitle -notlike "Balatro AI #*") {
        $needClose = $true
    } elseif ($ep.MainWindowHandle -ne 0) {
        $rc = New-Object ClusterWin+RECT
        if ([ClusterWin]::GetWindowRect($ep.MainWindowHandle, [ref]$rc)) {
            $curW = $rc.Right - $rc.Left
            if ($curW -gt ($EffW + 80)) {
                $needClose = $true
            }
        }
    }
    if ($needClose) {
        Write-Host "[CLEANUP] Closing oversized/legacy Balatro instance (PID=$($ep.Id), Title='$($ep.MainWindowTitle)')..." -ForegroundColor Yellow
        Stop-Process -Id $ep.Id -Force -ErrorAction SilentlyContinue
        Start-Sleep -Milliseconds 350
    }
}

for ($i = 0; $i -lt $Count; $i++) {
    $port = $BasePort + $i
    $wid = $i + 1
    $col = $i % $Cols
    $row = [int][Math]::Floor($i / $Cols)
    $wx = $Area.X + ($col * $StepX) + 4
    $wy = $Area.Y + ($row * $StepY) + 4

    if (Test-BridgePort -Port $port -ExpectedWorkerId $wid) {
        Write-Host "[SKIP] Worker #$wid already listening on 127.0.0.1:$port" -ForegroundColor Yellow
        continue
    }

    $env:BALATRO_AI_PORT = "$port"
    $env:BALATRO_AI_WORKER_ID = "$wid"
    $env:BALATRO_AI_NOSAVE = "1"
    $env:BALATRO_AI_TITLE = "Balatro AI #$wid [Port $port]"
    $env:BALATRO_AI_WIN_X = "$wx"
    $env:BALATRO_AI_WIN_Y = "$wy"
    $env:BALATRO_AI_WIN_W = "$EffW"
    $env:BALATRO_AI_WIN_H = "$EffH"

    $proc = Start-Process -FilePath $ExePath -WorkingDirectory $RepoRoot -PassThru
    Write-Host "[START] Worker #$wid (PID=$($proc.Id)) -> 127.0.0.1:$port [$($EffW)x$($EffH) at ($wx, $wy)]" -ForegroundColor Green
    Start-Sleep -Milliseconds 450
}

Remove-Item Env:\BALATRO_AI_PORT -ErrorAction SilentlyContinue
Remove-Item Env:\BALATRO_AI_WORKER_ID -ErrorAction SilentlyContinue
Remove-Item Env:\BALATRO_AI_NOSAVE -ErrorAction SilentlyContinue
Remove-Item Env:\BALATRO_AI_TITLE -ErrorAction SilentlyContinue
Remove-Item Env:\BALATRO_AI_WIN_X -ErrorAction SilentlyContinue
Remove-Item Env:\BALATRO_AI_WIN_Y -ErrorAction SilentlyContinue
Remove-Item Env:\BALATRO_AI_WIN_W -ErrorAction SilentlyContinue
Remove-Item Env:\BALATRO_AI_WIN_H -ErrorAction SilentlyContinue

$Deadline = (Get-Date).AddSeconds(35)
while ((Get-Date) -lt $Deadline) {
    $readyCount = 0
    for ($i = 0; $i -lt $Count; $i++) {
        if (Test-BridgePort -Port ($BasePort + $i) -ExpectedWorkerId ($i + 1)) {
            $readyCount++
        }
    }
    if ($readyCount -ge $Count) {
        $EndPort = $BasePort + $Count - 1
        Write-Host ""
        Write-Host "[READY] All $Count/$Count live Balatro.exe workers online at $($EffW)x$($EffH) (ports $BasePort-$EndPort, muted, save-isolated)!" -ForegroundColor Cyan
        exit 0
    }
    Start-Sleep -Milliseconds 500
}

Write-Warning "Timed out waiting for all $Count workers to respond; check open windows."
exit 1
