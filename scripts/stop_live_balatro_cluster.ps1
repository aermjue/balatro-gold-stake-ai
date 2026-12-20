param(
    [switch]$All
)

$procs = Get-Process -Name "Balatro" -ErrorAction SilentlyContinue
$stopped = 0
foreach ($p in $procs) {
    if ($All -or ($p.MainWindowTitle -like "Balatro AI #*")) {
        Stop-Process -Id $p.Id -Force -ErrorAction SilentlyContinue
        $stopped++
    }
}
Write-Host "[STOPPED] Closed $stopped Balatro worker window(s)." -ForegroundColor Cyan
