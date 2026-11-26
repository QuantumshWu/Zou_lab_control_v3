# The motion solver's baselines (apps\atom-workbench\rust-solver\measure\baselines.tsv, one line per measurement
# that tools\motion_measure.ps1 -Record appended, keyed by the commit and the scene): what changed between neighbours.
#   powershell -File tools\motion_baseline.ps1 [-Scene PGC3D] [-Last 2] [-All] [-Worktree <path>]
# For each scene, each line against the one before it of the same scene and the same engine (v4, v3) and stage:
# every count that changed, then every time that changed by more than 10 % (times move with the machine's load;
# the line's time.clock_pct and time.others_cores say how loaded it was). -Last n compares the last n lines of each
# scene (default 2: the latest against the one before); -All every neighbouring pair; -List prints the lines;
# -Versus the latest v4 line of each scene against its v3 line (the old engine's, `Engine` v3), side by side on the
# keys both have, and the keys only one has.
param(
    [string]$Scene,
    [int]$Last = 2,
    [switch]$All,
    [switch]$List,
    [switch]$Versus,
    [string]$Worktree
)
$ErrorActionPreference = 'Stop'
. (Join-Path $PSScriptRoot 'motion_common.ps1')
$file = Join-Path (Get-ZlcMotionWorkspace $Worktree) 'measure\baselines.tsv'
if (-not (Test-Path -LiteralPath $file)) { throw "No baselines yet ($file): tools\motion_measure.ps1 -Record writes them." }

# A line: commit, scene, date, engine, then key=value fields.
$rows = foreach ($line in Get-Content -LiteralPath $file -Encoding utf8) {
    if (-not $line.Trim() -or $line.StartsWith('#')) { continue }
    $f = $line -split "`t"
    $values = [ordered]@{}
    foreach ($kv in $f[4..($f.Count - 1)]) { $i = $kv.IndexOf('='); if ($i -gt 0) { $values[$kv.Substring(0, $i)] = $kv.Substring($i + 1) } }
    [pscustomobject]@{ Commit = $f[0]; Scene = $f[1]; Date = $f[2]; Engine = $f[3]; Upto = $values['upto']; Values = $values }
}
if ($Scene) { $rows = @($rows | Where-Object { $_.Scene -eq $Scene }) }
if ($List) {
    foreach ($r in $rows) { Write-Host "$($r.Date)  $($r.Engine) $($r.Commit)  $($r.Scene) up to $($r.Upto)" }
    exit 0
}

if ($Versus) {
    foreach ($group in ($rows | Group-Object Scene)) {
        $v4 = @($group.Group | Where-Object { $_.Engine -eq 'v4' }) | Select-Object -Last 1
        $v3 = @($group.Group | Where-Object { $_.Engine -eq 'v3' }) | Select-Object -Last 1
        if (-not $v4 -or -not $v3) { Write-Host "== $($group.Name): no v4 and v3 lines both"; continue }
        Write-Host "== $($group.Name): v4 $($v4.Commit) (up to $($v4.Upto), $($v4.Date)) | v3 $($v3.Commit) ($($v3.Date))"
        foreach ($k in $v4.Values.Keys) { if ($v3.Values.Contains($k)) { Write-Host ("  {0,-28} {1,-22} | {2}" -f $k, $v4.Values[$k], $v3.Values[$k]) } }
        $only4 = @($v4.Values.Keys | Where-Object { -not $v3.Values.Contains($_) })
        $only3 = @($v3.Values.Keys | Where-Object { -not $v4.Values.Contains($_) })
        Write-Host "  v4 only: $($only4 -join ', ')"
        foreach ($k in $only3) { Write-Host ("  v3 only {0,-20} {1}" -f $k, $v3.Values[$k]) }
    }
    exit 0
}

# A time: a key ending in _s, _gb, or under time.; everything else is a count.
$isTime = { param($k) $k -like '*_s' -or $k -like '*_gb' -or $k -like 'time.*' }
foreach ($group in ($rows | Group-Object Scene, Engine, Upto)) {
    $same = @($group.Group)
    $from = if ($All) { 1 } else { [Math]::Max(1, $same.Count - $Last + 1) }
    for ($i = $from; $i -lt $same.Count; $i++) {
        $a = $same[$i - 1]; $b = $same[$i]
        Write-Host "== $($b.Scene) ($($b.Engine), up to $($b.Upto)): $($a.Commit) ($($a.Date)) -> $($b.Commit) ($($b.Date))"
        $keys = @($a.Values.Keys) + @($b.Values.Keys | Where-Object { -not $a.Values.Contains($_) })
        $counts = @(); $times = @()
        foreach ($k in $keys) {
            $x = $a.Values[$k]; $y = $b.Values[$k]
            if ($x -eq $y) { continue }
            if (& $isTime $k) {
                $p = 0.0; $q = 0.0
                if ([double]::TryParse($x, [ref]$p) -and [double]::TryParse($y, [ref]$q) -and $p -ne 0 -and [Math]::Abs($q / $p - 1) -le 0.1) { continue }
                $times += "  $k  $x -> $y"
            } else {
                $counts += "  $k  $x -> $y"
            }
        }
        if ($counts.Count -eq 0) { Write-Host '  counts: none changed' } else { Write-Host '  counts:'; $counts | ForEach-Object { Write-Host $_ } }
        if ($times.Count -gt 0) { Write-Host '  times (beyond 10 %):'; $times | ForEach-Object { Write-Host $_ } }
    }
}
