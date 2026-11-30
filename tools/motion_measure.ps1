# The motion solver's measurement entry: one scene run to a stage, its stage log shown as it runs, a fixed summary
# at the end -- under the timing lock, a time guard and a memory cap.
#   powershell -File tools\motion_measure.ps1 [-Scene PGC3D | -Request <file>] [-Upto scout|tables|pilot|product|full]
#       [-Worktree <path>] [-TargetDir <path>] [-MaxSeconds 300] [-MaxGB 8] [-NoTrace] [-NoBuild] [-Record]
#       [-Affinity <hex mask>]  (the run's cores, e.g. 3C03 for this machine's six performance cores; with
#       RAYON_NUM_THREADS set to their number)
# - Scene: a request in apps\atom-workbench\rust-solver\motion\refs\requests, <Scene>.json or <Scene>_1ms.json.
# - Upto: the last stage. scout..product run on the model given outright (the chain's first, G: no selection);
#   full runs the whole solve, the selection included (motion-solve measure::measure).
# - The guard: over MaxSeconds (default 300) the run is killed, and the last stage-log lines and the stage it was
#   in are printed; over MaxGB its allocations fail. Either way nothing is left running.
# - The summary: counts first (trajectories, steps, jumps, nodes walked, counted work, decisions, the tightest
#   looks, the result's digest), then times (wall and CPU seconds per stage, peak memory) with the machine's state
#   over the run: the effective clock (% of base, median of 2-s samples) and the cores the other processes took.
# - Record: the summary appended as one line to apps\atom-workbench\rust-solver\measure\baselines.tsv, keyed by
#   the commit and the scene (tools\motion_baseline.ps1 compares the lines); -Commit names the line's commit (default
#   the worktree's HEAD, +dirty with uncommitted solver changes), -Baselines another file (e.g. this checkout's
#   while -Worktree measures another).
param(
    [string]$Scene = 'PGC3D',
    [string]$Request,
    [ValidateSet('scout', 'tables', 'pilot', 'product', 'full')][string]$Upto = 'product',
    [string]$Worktree,
    [string]$TargetDir,
    [int]$MaxSeconds = 300,
    [double]$MaxGB = 8,
    [switch]$NoTrace,
    [switch]$NoBuild,
    [switch]$Record,
    [string]$Commit,
    [string]$Affinity,
    [string]$Baselines,
    [string]$Exe
)
$ErrorActionPreference = 'Stop'
. (Join-Path $PSScriptRoot 'motion_common.ps1')
if (-not $Worktree) { $Worktree = Get-ZlcCheckout }
$workspace = Get-ZlcMotionWorkspace $Worktree
if (-not $Request) {
    $dir = Join-Path $workspace 'motion\refs\requests'
    $Request = @("$Scene.json", "$($Scene)_1ms.json") | ForEach-Object { Join-Path $dir $_ } | Where-Object { Test-Path -LiteralPath $_ } | Select-Object -First 1
    if (-not $Request) { throw "No request for scene $Scene in $dir" }
} else {
    $Scene = [IO.Path]::GetFileNameWithoutExtension($Request)
}
$Request = (Resolve-Path -LiteralPath $Request).Path
if (-not $TargetDir) { $TargetDir = Join-Path $workspace 'target' }

# The test executable: built (under the lock) and found by cargo's own report of it; -Exe (LIMIT_K round 6) runs a kept copy.
$saved = Save-ZlcMotionEnv
if ($Exe) { $source = $Exe } else {
try {
    $cargo = Set-ZlcMotionCargoEnv $Worktree $TargetDir
    $arguments = @('test', '--manifest-path', (Join-Path $workspace 'Cargo.toml'), '--release', '--target', 'x86_64-pc-windows-msvc', '-p', 'motion-solve', '--lib', '--no-run', '--message-format=json')
    if ($NoBuild) { $arguments += '--offline' }
    Enter-ZlcTimingLock 'build'
    try {
        # From the workspace's folder: cargo reads appstom-workbench\.cargo\config.toml (the AVX2 and FMA kernels) there.
        Push-Location -LiteralPath $workspace
        try { $lines = @(Invoke-Program { & $cargo @arguments 2>$null }) } finally { Pop-Location }
        if ($LASTEXITCODE -ne 0) {
            Push-Location -LiteralPath $workspace
            try { Invoke-Program { & $cargo @($arguments | Where-Object { $_ -ne '--message-format=json' }) } } finally { Pop-Location }
            throw "the build failed ($LASTEXITCODE)"
        }
    } finally { Exit-ZlcTimingLock }
    $built = $lines | Where-Object { $_ -like '*"executable":"*' } | ForEach-Object { $_ | ConvertFrom-Json } |
        Where-Object { $_.target.name -eq 'motion_solve' -and $_.executable } | Select-Object -First 1
    if (-not $built) { throw 'cargo named no motion_solve test executable' }
    $source = $built.executable
} finally { Restore-ZlcMotionEnv $saved }
}

$runDir = Join-Path $TargetDir 'measure'
New-Item -ItemType Directory -Force -Path $runDir | Out-Null
$stamp = Get-Date -Format 'yyyyMMdd-HHmmss'
$exe = Join-Path $runDir "zlcmeasure_$PID.exe"
Copy-Item -LiteralPath $source -Destination $exe -Force
$outFile = Join-Path $runDir "$Scene-$Upto-$stamp.out.txt"
$logFile = Join-Path $runDir "$Scene-$Upto-$stamp.log.txt"
if ($Commit) { $commit = $Commit } else {
    $commit = (& git -C $Worktree rev-parse --short=8 HEAD).Trim()
    if (& git -C $Worktree status --porcelain --untracked-files=no -- apps/atom-workbench/rust-solver ':!apps/atom-workbench/rust-solver/measure') { $commit += '+dirty' }
}
Write-Host "== measure: $Scene ($Request), up to $Upto, commit $commit, guard $MaxSeconds s / $MaxGB GB"
Write-Host "   stage log: $logFile"

$env:ZLC_REQUEST = $Request
$env:ZLC_UPTO = $Upto
$env:ZLC_TRACE = if ($NoTrace) { '0' } else { '1' }
$base = (Get-CimInstance Win32_Processor | Select-Object -First 1).MaxClockSpeed
$clock = @(); $others = @()
$killed = $false
Enter-ZlcTimingLock "measure $Scene $Upto"
try {
    Initialize-ZlcJob
    $info = New-Object System.Diagnostics.ProcessStartInfo
    $info.FileName = $exe
    $info.Arguments = 'measure::measure --exact --ignored --nocapture --test-threads=1'
    $info.UseShellExecute = $false
    $info.RedirectStandardOutput = $true
    $info.RedirectStandardError = $true
    $info.WorkingDirectory = Join-Path $workspace 'motion-solve'
    $started = Get-Date
    $process = [System.Diagnostics.Process]::Start($info)
    $job = [ZlcJob]::Cap($process.Handle, [uint64]($MaxGB * 1GB))
    if ($Affinity) { $process.ProcessorAffinity = [IntPtr][Convert]::ToInt64($Affinity, 16) }
    $stdout = $process.StandardOutput.ReadToEndAsync()
    $logWriter = [IO.StreamWriter]::new($logFile, $false, [Text.UTF8Encoding]::new($false))
    $pending = $process.StandardError.ReadLineAsync()
    $lastStage = ''; $tail = [System.Collections.Generic.Queue[string]]::new()
    $prev = @{}; foreach ($p in Get-Process) { $prev[$p.Id] = $p.CPU }
    $sampled = Get-Date
    while ($true) {
        # The stage log as it comes.
        while ($pending.IsCompleted) {
            $line = $pending.Result
            if ($null -eq $line) { break }
            $logWriter.WriteLine($line); $logWriter.Flush()
            Write-Host $line
            if ($line -match '\[stage\]') { $lastStage = $line }
            $tail.Enqueue($line); if ($tail.Count -gt 12) { [void]$tail.Dequeue() }
            $pending = $process.StandardError.ReadLineAsync()
        }
        if ($process.HasExited -and ($pending.IsCompleted -and $null -eq $pending.Result)) { break }
        if ($process.HasExited -and -not $pending.IsCompleted) { Start-Sleep -Milliseconds 100; continue }
        if (((Get-Date) - $started).TotalSeconds -gt $MaxSeconds) {
            $killed = $true
            & taskkill.exe /T /F /PID $process.Id 2>&1 | Out-Null
            $process.WaitForExit(10000) | Out-Null
            break
        }
        # The machine every 2 s: the effective clock and the cores the other processes took.
        if (((Get-Date) - $sampled).TotalSeconds -ge 2) {
            # A sample the counter cannot give (it throws on a bad read) is a sample not taken; the run goes on.
            try {
                $c = (Get-Counter '\Processor Information(_Total)\% Processor Performance' -ErrorAction Stop).CounterSamples
                if ($c) { $clock += $c[0].CookedValue }
            } catch { }
            $now = Get-Date; $span = ($now - $sampled).TotalSeconds; $sampled = $now
            $sum = 0.0; $next = @{}
            foreach ($p in Get-Process) {
                $next[$p.Id] = $p.CPU
                if ($p.Id -ne $process.Id -and $p.Id -ne $PID -and $p.CPU -and $prev.ContainsKey($p.Id) -and $prev[$p.Id]) { $sum += $p.CPU - $prev[$p.Id] }
            }
            $prev = $next
            $others += $sum / $span
        } else { Start-Sleep -Milliseconds 200 }
    }
    $wall = ((Get-Date) - $started).TotalSeconds
    $logWriter.Close()
    $out = $stdout.Result
    Set-Content -LiteralPath $outFile -Value $out -Encoding utf8
    $code = if ($killed) { 124 } else { $process.ExitCode }
} finally {
    Exit-ZlcTimingLock
    Remove-Item -LiteralPath $exe -Force -ErrorAction SilentlyContinue
}

$median = { param($xs) if (-not $xs -or $xs.Count -eq 0) { return 'nan' }; $s = @($xs | Sort-Object); '{0:N2}' -f $s[[int][Math]::Floor(($s.Count - 1) / 2)] }
if ($killed) {
    Write-Host ''
    Write-Host "== guard: over $MaxSeconds s, killed. Stuck in: $(if ($lastStage) { $lastStage } else { 'before the first stage' })"
    Write-Host '   the last stage-log lines:'
    foreach ($l in $tail) { Write-Host "   $l" }
}
$summary = @($out -split "`r?`n" | Where-Object { $_ -like 'summary *' } | ForEach-Object { $_.Substring(8) })
$summary += "time.clock_pct $(& $median $clock)"
$summary += "time.others_cores $(& $median $others)"
$summary += "time.script_wall_s $('{0:N1}' -f $wall)"
$summary += "exit $code"
Write-Host ''
Write-Host "== summary: $Scene up to $Upto, commit $commit"
foreach ($l in $summary) { Write-Host "  $l" }
if ($code -ne 0 -and -not $killed) {
    Write-Host '   the run failed; its output:'
    Write-Host $out
}
if ($Record) {
    $file = if ($Baselines) { $Baselines } else { Join-Path $workspace 'measure\baselines.tsv' }
    New-Item -ItemType Directory -Force -Path (Split-Path -Parent $file) | Out-Null
    $fields = @($commit, $Scene, (Get-Date -Format 'yyyy-MM-dd HH:mm'), 'v4') + @($summary | ForEach-Object { $_ -replace '^(\S+) ', '$1=' })
    [IO.File]::AppendAllText($file, ($fields -join "`t") + "`r`n", [Text.UTF8Encoding]::new($false))
    Write-Host "   recorded in $file"
}
exit $code
