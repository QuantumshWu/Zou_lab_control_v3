# What the motion solver's research scripts share (motion_cargo.ps1, motion_measure.ps1, motion_baseline.ps1):
# the machine's local settings, the toolchain's environment for the rust-solver workspace of any worktree, and the
# timing lock. Dot-sourced by the scripts beside it.
#
# Local settings: tools\motion_local.ps1 (not in git; copy tools\motion_local.example.ps1). Every machine path the
# scripts need beyond the toolchain is set there.

. (Join-Path $PSScriptRoot 'tools_root.ps1')

# The local settings' defaults; motion_local.ps1 overrides them.
$ZlcMotionTimingLock = Join-Path ([IO.Path]::GetTempPath()) 'zlc_motion_timing.lock'
$ZlcMotionLockOwner = 'measure'
$ZlcMotionLockStaleMinutes = 7
$local = Join-Path $PSScriptRoot 'motion_local.ps1'
if (Test-Path -LiteralPath $local) { . $local }

# The rust-solver workspace of a worktree (default: this checkout).
function Get-ZlcMotionWorkspace([string]$Worktree) {
    if (-not $Worktree) { $Worktree = Get-ZlcCheckout }
    $workspace = Join-Path $Worktree 'apps\atom-workbench\rust-solver'
    if (-not (Test-Path -LiteralPath (Join-Path $workspace 'Cargo.toml'))) { throw "No rust-solver workspace in $Worktree" }
    (Resolve-Path -LiteralPath $workspace).Path
}

# The tools folder: this checkout's .tools, else the main checkout's (a worktree shares its git common dir), else
# ZLC_V3_TOOLS -- as tools\atom_workbench.ps1 finds it.
function Set-ZlcMotionToolsRoot([string]$Worktree) {
    if ($env:ZLC_V3_TOOLS) { return }
    if (-not $Worktree) { $Worktree = Get-ZlcCheckout }
    if (Test-Path -LiteralPath (Join-Path $Worktree '.tools')) { $env:ZLC_V3_TOOLS = Join-Path $Worktree '.tools'; return }
    $common = (& git -C $Worktree rev-parse --path-format=absolute --git-common-dir).Trim()
    $shared = Join-Path (Split-Path -Parent $common) '.tools'
    if (Test-Path -LiteralPath $shared) { $env:ZLC_V3_TOOLS = $shared }
}

# The environment cargo needs for the rust-solver workspace, set in this process (the caller restores it): the
# portable toolchain, its MSVC-target linker and SDK, the private target directory, the OpenBLAS the solver's
# linear algebra loads. Returns the cargo executable.
$ZlcMotionEnvNames = @('PATH', 'RUSTC', 'CARGO_HOME', 'CARGO_TARGET_DIR', 'CARGO_TARGET_X86_64_PC_WINDOWS_MSVC_LINKER', 'LIB', 'ATOM_OPENBLAS_DLL', 'ZLC_V3_TOOLS')
function Set-ZlcMotionCargoEnv([string]$Worktree, [string]$TargetDir) {
    Set-ZlcMotionToolsRoot $Worktree
    $paths = Get-ZlcToolchainPaths
    if (-not (Test-Path -LiteralPath $paths.Cargo)) { throw "The portable Rust toolchain is not installed ($($paths.Cargo)). Run tools\dev_setup.ps1." }
    $workspace = Get-ZlcMotionWorkspace $Worktree
    if (-not $TargetDir) { $TargetDir = Join-Path $workspace 'target' }
    # One target directory, one worktree: cargo takes a crate built from another worktree's older files as fresh
    # (the same crate names, older modification times), so a target shared between worktrees runs the wrong code.
    $marker = Join-Path $TargetDir '.zlc_worktree'
    $mine = (Resolve-Path -LiteralPath $workspace).Path
    if (Test-Path -LiteralPath $marker) {
        $owner = (Get-Content -LiteralPath $marker -Raw).Trim()
        if ($owner -ne $mine) { throw "The target $TargetDir is $owner's; give this worktree its own (-TargetDir), or delete $marker after a clean." }
    } else {
        New-Item -ItemType Directory -Force -Path $TargetDir | Out-Null
        Set-Content -LiteralPath $marker -Value $mine -Encoding ascii
    }
    $env:PATH = "$($paths.Rust)\bin;$($paths.Rust)\lib\rustlib\x86_64-pc-windows-gnu\bin;$env:PATH"
    $env:RUSTC = Join-Path $paths.Rust 'bin\rustc.exe'
    $env:CARGO_HOME = $paths.CargoHome
    $env:CARGO_TARGET_DIR = $TargetDir
    $env:CARGO_TARGET_X86_64_PC_WINDOWS_MSVC_LINKER = $paths.Linker
    $env:LIB = (@('crt\lib\x86_64', 'sdk\lib\um\x86_64', 'sdk\lib\ucrt\x86_64') | ForEach-Object { Join-Path $paths.Sdk $_ }) -join ';'
    if (-not $env:ATOM_OPENBLAS_DLL) {
        $blas = Get-ChildItem -Path (Join-Path (Get-ZlcToolsRoot) 'science-env\Lib\site-packages\scipy.libs') -Filter 'libscipy_openblas*.dll' -ErrorAction SilentlyContinue | Select-Object -First 1
        if ($blas) { $env:ATOM_OPENBLAS_DLL = $blas.FullName }
    }
    $paths.Cargo
}

function Save-ZlcMotionEnv { $saved = @{}; foreach ($n in $ZlcMotionEnvNames) { $saved[$n] = [Environment]::GetEnvironmentVariable($n, 'Process') }; $saved }
function Restore-ZlcMotionEnv($saved) { foreach ($n in $ZlcMotionEnvNames) { [Environment]::SetEnvironmentVariable($n, $saved[$n], 'Process') } }

# The timing lock (a directory: creating it is atomic), held around every build and every timed run so that two
# heavy jobs never share the machine. A lock older than $ZlcMotionLockStaleMinutes is stale: removed, and said so.
function Enter-ZlcTimingLock([string]$What) {
    if ($env:ZLC_KNOLOCK) { return }  # LIMIT-K research: the caller (k_hold.ps1) holds the lock
    $owner = Join-Path $ZlcMotionTimingLock 'owner.txt'
    $said = $false
    while ($true) {
        try {
            New-Item -ItemType Directory -Path $ZlcMotionTimingLock -ErrorAction Stop | Out-Null
            Set-Content -LiteralPath $owner -Value "$ZlcMotionLockOwner $What $(Get-Date -Format 'yyyy-MM-dd HH:mm:ss')" -Encoding utf8
            return
        } catch {
            $age = try { if (Test-Path -LiteralPath $owner) { ((Get-Date) - (Get-Item -LiteralPath $owner -ErrorAction Stop).LastWriteTime).TotalMinutes } else { 0 } } catch { 0 }
            if ($age -gt $ZlcMotionLockStaleMinutes) {
                Write-Host "timing lock: stale ($([int]$age) min, $(Get-Content -LiteralPath $owner -Raw)) -- removed"
                Remove-Item -LiteralPath $ZlcMotionTimingLock -Recurse -Force -ErrorAction SilentlyContinue
                continue
            }
            if (-not $said) {
                $held = try { (Get-Content -LiteralPath $owner -Raw -ErrorAction Stop).Trim() } catch { '?' }
                Write-Host "timing lock: held by $held; waiting"
                $said = $true
            }
            Start-Sleep -Seconds 1
        }
    }
}
function Exit-ZlcTimingLock { if ($env:ZLC_KNOLOCK) { return }; Remove-Item -LiteralPath $ZlcMotionTimingLock -Recurse -Force -ErrorAction SilentlyContinue }

# The job object type: a memory cap and kill-on-close for a process the scripts start (ZlcJob::Cap).
function Initialize-ZlcJob {
    if (-not ('ZlcJob' -as [type])) {
        Add-Type -TypeDefinition @'
using System;
using System.Runtime.InteropServices;
public static class ZlcJob {
    [DllImport("kernel32.dll", CharSet = CharSet.Unicode, SetLastError = true)] static extern IntPtr CreateJobObject(IntPtr a, string name);
    [DllImport("kernel32.dll", SetLastError = true)] static extern bool SetInformationJobObject(IntPtr job, int cls, IntPtr info, uint length);
    [DllImport("kernel32.dll", SetLastError = true)] static extern bool AssignProcessToJobObject(IntPtr job, IntPtr process);
    [StructLayout(LayoutKind.Sequential)] struct Basic {
        public long PerProcessUserTimeLimit; public long PerJobUserTimeLimit; public uint LimitFlags;
        public UIntPtr MinimumWorkingSetSize; public UIntPtr MaximumWorkingSetSize; public uint ActiveProcessLimit;
        public UIntPtr Affinity; public uint PriorityClass; public uint SchedulingClass;
    }
    [StructLayout(LayoutKind.Sequential)] struct IoCounters { public ulong a, b, c, d, e, f; }
    [StructLayout(LayoutKind.Sequential)] struct Extended {
        public Basic Basic; public IoCounters Io; public UIntPtr ProcessMemoryLimit; public UIntPtr JobMemoryLimit;
        public UIntPtr PeakProcessMemoryUsed; public UIntPtr PeakJobMemoryUsed;
    }
    // A process put in a job of at most `bytes` committed memory together, killed when the job's last handle closes.
    public static IntPtr Cap(IntPtr process, ulong bytes) {
        IntPtr job = CreateJobObject(IntPtr.Zero, null);
        if (job == IntPtr.Zero) throw new Exception("CreateJobObject failed: " + Marshal.GetLastWin32Error());
        Extended e = new Extended();
        e.Basic.LimitFlags = 0x00000200 | 0x00002000;
        e.JobMemoryLimit = (UIntPtr)bytes;
        int n = Marshal.SizeOf(typeof(Extended));
        IntPtr p = Marshal.AllocHGlobal(n);
        try {
            Marshal.StructureToPtr(e, p, false);
            if (!SetInformationJobObject(job, 9, p, (uint)n)) throw new Exception("SetInformationJobObject failed: " + Marshal.GetLastWin32Error());
        } finally { Marshal.FreeHGlobal(p); }
        if (!AssignProcessToJobObject(job, process)) throw new Exception("AssignProcessToJobObject failed: " + Marshal.GetLastWin32Error());
        return job;
    }
}
'@
    }
}
