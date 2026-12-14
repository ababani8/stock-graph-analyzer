# Registers the two weekday runs of the live paper bots (scripts/live_bots.py) in Windows Task Scheduler (Israel time):
#   15:05  premarket  (08:05 or 09:05 New York, always before the 09:30 open)
#   23:40  close      (16:40 or 17:40 New York, after the daily bar is final)
# Missed runs (computer off/asleep) start as soon as possible; the bot catches up day by day.
# Remove with: Unregister-ScheduledTask -TaskName "TraderBot B-bot*" -Confirm:$false
$cmd = Join-Path $PSScriptRoot "live_b_run.cmd"
$set = New-ScheduledTaskSettingsSet -StartWhenAvailable -WakeToRun -ExecutionTimeLimit (New-TimeSpan -Minutes 30)
$runs = @(@{n = "TraderBot B-bot premarket"; a = "premarket"; at = "15:05"},
          @{n = "TraderBot B-bot close"; a = "close"; at = "23:40"})
foreach ($t in $runs) {
    $act = New-ScheduledTaskAction -Execute "cmd.exe" -Argument "/c `"$cmd`" $($t.a)"
    $trg = New-ScheduledTaskTrigger -Weekly -DaysOfWeek Monday, Tuesday, Wednesday, Thursday, Friday -At $t.at
    Register-ScheduledTask -TaskName $t.n -Action $act -Trigger $trg -Settings $set `
        -Description "Live paper bot, B only (stock-graph-analyzer/scripts/live_b.py)" -Force | Out-Null
}
Get-ScheduledTask -TaskName "TraderBot B-bot*" | Get-ScheduledTaskInfo | Select-Object TaskName, NextRunTime
