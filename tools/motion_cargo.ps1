# cargo for the motion solver's rust-solver workspace (apps\atom-workbench\rust-solver) of any worktree, with the
# portable toolchain, the MSVC target and a private target directory, under the timing lock:
#   powershell -File tools\motion_cargo.ps1 [-Worktree <path>] [-TargetDir <path>] [-NoLock] <cargo arguments...>
# e.g. powershell -File tools\motion_cargo.ps1 test -p motion-solve --lib -- pilot::tests
# The workspace's manifest, --release and --target x86_64-pc-windows-msvc follow the subcommand; the target
# directory is the workspace's own target\ unless given. The caller's environment is restored. Exit code: cargo's.
# (No param block: PowerShell would take cargo's own options, -p and --, for this script's.)
$ErrorActionPreference = 'Stop'
. (Join-Path $PSScriptRoot 'motion_common.ps1')
$Worktree = $null; $TargetDir = $null; $NoLock = $false
$rest = [System.Collections.Generic.List[string]]::new(); foreach ($a in $args) { $rest.Add([string]$a) }
while ($rest.Count -gt 0) {
    if ($rest[0] -eq '-Worktree') { $Worktree = $rest[1]; $rest.RemoveRange(0, 2) }
    elseif ($rest[0] -eq '-TargetDir') { $TargetDir = $rest[1]; $rest.RemoveRange(0, 2) }
    elseif ($rest[0] -eq '-NoLock') { $NoLock = $true; $rest.RemoveAt(0) }
    else { break }
}
if ($rest.Count -eq 0) { throw 'motion_cargo.ps1: no cargo arguments (e.g. test -p motion-solve --lib -- pilot::tests)' }
$saved = Save-ZlcMotionEnv
$code = 1
try {
    $cargo = Set-ZlcMotionCargoEnv $Worktree $TargetDir
    $workspace = Get-ZlcMotionWorkspace $Worktree
    $arguments = @($rest[0], '--manifest-path', (Join-Path $workspace 'Cargo.toml'), '--release', '--target', 'x86_64-pc-windows-msvc') + @($rest | Select-Object -Skip 1)
    if (-not $NoLock) { Enter-ZlcTimingLock "cargo $($rest[0])" }
    try {
        # From the workspace's folder: cargo reads appstom-workbench\.cargo\config.toml (the AVX2 and FMA kernels) there.
        Push-Location -LiteralPath $workspace
        try { Invoke-Program { & $cargo @arguments }; $code = $LASTEXITCODE } finally { Pop-Location }
    } finally {
        if (-not $NoLock) { Exit-ZlcTimingLock }
    }
} finally {
    Restore-ZlcMotionEnv $saved
}
exit $code
