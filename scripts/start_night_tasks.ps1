# Start the overnight jobs as Windows scheduled tasks, so they run without Claude or VS Code:
#   BrainSWAT-Night      scripts/run_night.py       (the computing queue, results/pipeline/queue_night0.json)
#   BrainSWAT-Downloads  scripts/fetch_open_data.py (open datasets into external/)
#   BrainSWAT-Report10   scripts/morning_report.py  at 10:00 (a report even if steps are still running)
# Each task starts at logon and is re-tried every 30 minutes (it exits at once if already running or finished),
# and may wake the computer, so a sleep or reboot loses no finished work.
#
#   powershell -ExecutionPolicy Bypass -File scripts/start_night_tasks.ps1 [-Only Night|Downloads|Report]
#   powershell -ExecutionPolicy Bypass -File scripts/start_night_tasks.ps1 -Remove
param([switch]$Remove, [string]$Only = "")

$root = Split-Path -Parent $PSScriptRoot
$python = Join-Path $root ".venv\Scripts\pythonw.exe"
if (-not (Test-Path $python)) { throw "Python not found at $python" }
$user = "$env:USERDOMAIN\$env:USERNAME"
$tasks = @{
    "Night"     = @{ Name = "BrainSWAT-Night";     Script = "scripts\run_night.py" }
    "Downloads" = @{ Name = "BrainSWAT-Downloads"; Script = "scripts\fetch_open_data.py" }
}

if ($Remove) {
    foreach ($n in @("BrainSWAT-Night", "BrainSWAT-Downloads", "BrainSWAT-Report10")) {
        Unregister-ScheduledTask -TaskName $n -Confirm:$false -ErrorAction SilentlyContinue
    }
    Write-Output "Removed the BrainSWAT tasks"
    return
}

$settings = New-ScheduledTaskSettingsSet -AllowStartIfOnBatteries -DontStopIfGoingOnBatteries -WakeToRun `
    -StartWhenAvailable -ExecutionTimeLimit ([TimeSpan]::Zero) -MultipleInstances IgnoreNew `
    -RestartCount 3 -RestartInterval (New-TimeSpan -Minutes 2)

foreach ($key in $tasks.Keys) {
    if ($Only -and $Only -ne $key) { continue }
    $t = $tasks[$key]
    $action = New-ScheduledTaskAction -Execute $python -Argument $t.Script -WorkingDirectory $root
    $logon = New-ScheduledTaskTrigger -AtLogOn -User $user
    $repeat = New-ScheduledTaskTrigger -Once -At (Get-Date).AddMinutes(1) `
        -RepetitionInterval (New-TimeSpan -Minutes 30) -RepetitionDuration (New-TimeSpan -Hours 16)
    Register-ScheduledTask -TaskName $t.Name -Action $action -Trigger @($logon, $repeat) -Settings $settings `
        -Description "Brain SWAT overnight job (resumable)" -Force | Out-Null
    Start-ScheduledTask -TaskName $t.Name
    Write-Output "Started $($t.Name)"
}

if (-not $Only -or $Only -eq "Report") {
    $at = (Get-Date).Date.AddHours(10)
    if ($at -lt (Get-Date)) { $at = $at.AddDays(1) }
    $action = New-ScheduledTaskAction -Execute $python -Argument "scripts\morning_report.py" -WorkingDirectory $root
    $trigger = New-ScheduledTaskTrigger -Once -At $at
    Register-ScheduledTask -TaskName "BrainSWAT-Report10" -Action $action -Trigger $trigger -Settings $settings `
        -Description "Brain SWAT morning report at 10:00" -Force | Out-Null
    Write-Output "Morning report scheduled for $at"
}
