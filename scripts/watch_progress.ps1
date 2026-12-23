# Live progress of the Brain SWAT jobs. Read-only; refreshes every 10 seconds. Close the window to stop watching
# (the jobs themselves keep running).
$root = Split-Path -Parent $PSScriptRoot
Set-Location $root
$Host.UI.RawUI.WindowTitle = "Brain SWAT - live progress"
while ($true) {
    Clear-Host
    Write-Host "BRAIN SWAT - LIVE PROGRESS   (refreshes every 10 s; close this window any time)" -ForegroundColor Cyan
    Write-Host ("Now: " + (Get-Date -Format "HH:mm:ss")) -ForegroundColor DarkGray
    Write-Host ""

    $status = "results\pipeline\night_status.txt"
    if (Test-Path $status) { Write-Host ("STATUS:  " + (Get-Content $status -Raw).Trim()) -ForegroundColor Yellow }

    $cpu = Get-Process python*, pythonw* -ErrorAction SilentlyContinue
    $n = ($cpu | Measure-Object).Count
    if ($n -gt 0) { Write-Host "WORKING: yes - $n Python processes running" -ForegroundColor Green }
    else { Write-Host "WORKING: no Python process is running right now" -ForegroundColor Red }
    Write-Host ""

    # The current step's own progress line (e.g. "1025/5490")
    $line = (Get-Content $status -ErrorAction SilentlyContinue) -join ""
    if ($line -match "running (\S+)") {
        $step = $Matches[1]
        $log = "results\pipeline\night_$step.log"
        if (Test-Path $log) {
            $last = Get-Content $log -Tail 1
            Write-Host "CURRENT STEP: $step"
            Write-Host "  progress: $last"
            if ($last -match "(\d+)/(\d+)") {
                $pct = [math]::Round(100 * [int]$Matches[1] / [int]$Matches[2])
                $bar = ("#" * [math]::Floor($pct / 4)).PadRight(25, ".")
                Write-Host "  [$bar] $pct%" -ForegroundColor Green
            }
        }
    }
    Write-Host ""

    Write-Host "STEPS:"
    $q = Get-Content "results\pipeline\queue_night0.json" -Raw -ErrorAction SilentlyContinue | ConvertFrom-Json
    foreach ($s in $q) {
        $name = $s.name
        $mark = "   waiting "
        $color = "DarkGray"
        if (Test-Path "results\pipeline\night_$name.done") { $mark = "   done    "; $color = "Green" }
        elseif (Test-Path "results\pipeline\night_$name.failed") { $mark = "   FAILED  "; $color = "Red" }
        elseif (Test-Path "results\pipeline\night_$name.skipped") { $mark = "   skipped "; $color = "DarkYellow" }
        elseif ($line -match "running $name ") { $mark = "   RUNNING "; $color = "Yellow" }
        Write-Host ($mark + $name) -ForegroundColor $color
    }
    Write-Host ""
    Write-Host "Results so far: results\morning_report.md   (ask Claude to refresh it)" -ForegroundColor DarkGray
    Start-Sleep -Seconds 10
}
