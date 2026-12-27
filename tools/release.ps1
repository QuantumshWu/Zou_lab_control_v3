param(
    # Everything but the commit: the archive, bin\release.json, and the release in place on this computer. Prints that commit.
    [switch]$NoCommit,
    # Publish the release bin\release.json names, once its commit is pushed: a GitHub release
    # of that commit carrying the archive (gh). With -DryRun the command is only printed.
    [switch]$Publish,
    [switch]$DryRun
)
# The engine release a lab PC runs without a toolchain: build executables from the
# committed Rust sources and pack them into target\engine-releases\zlc-engine-<version>.tar.xz
# (tools\release_archive.py), checked by unpacking it as a lab PC does (tools\tar_xz.cs); write
# bin\release.json, which names that release (version yyyy.M.d.N, its tag, the source stamp and
# commit it was built from, the archive's name, size and sha256); put the release in place here as
# any lab PC does (tools\fetch_engine.ps1: bin\engine and bin\ai, neither in git), with the archive
# just made; commit bin\release.json. installation.exe downloads the archive from the release's
# GitHub page. Only this script writes bin\release.json.
$ErrorActionPreference = 'Stop'
trap { Write-Host "ERROR: $($_.Exception.Message)"; exit 1 }
. (Join-Path $PSScriptRoot 'tools_root.ps1')
$root = Get-ZlcCheckout
$record = Join-Path $root 'bin\release.json'
$archives = Join-Path $root 'target\engine-releases'

if ($Publish) {
    $release = Get-Content -LiteralPath $record -Raw | ConvertFrom-Json
    $archive = Join-Path $archives $release.asset.name
    if (-not (Test-Path -LiteralPath $archive)) { throw "$archive is not here: publish from the machine that built the release." }
    if ((Get-Item -LiteralPath $archive).Length -ne $release.asset.size -or (Get-FileHash -LiteralPath $archive -Algorithm SHA256).Hash.ToLowerInvariant() -ne $release.asset.sha256) {
        throw "$archive is not the archive bin\release.json names."
    }
    # The release is the commit that wrote bin\release.json; GitHub tags it there, so it is pushed first.
    $at = "$(& git -C $root log -1 --format=%H -- bin/release.json)".Trim()
    if (-not $at) { throw 'bin\release.json is not committed.' }
    if (-not @(& git -C $root branch -r --contains $at).Count) { throw "Push $at (the release commit) first." }
    $arguments = @('release', 'create', $release.tag, $archive, '--repo', $ZlcRepository, '--target', $at, '--title', "v$($release.version)", '--latest',
                   '--notes', "The engine built from commit $($release.commit); installation.exe downloads it.")
    Write-Host "gh $($arguments -join ' ')"
    if ($DryRun) { Write-Host 'Dry run: nothing was published.'; return }
    if (-not (Get-Command gh.exe -ErrorAction SilentlyContinue)) { throw 'gh (the GitHub CLI) is not on PATH.' }
    & gh.exe @arguments
    if ($LASTEXITCODE -ne 0) { throw 'gh release create failed.' }
    return
}

$gaps = @(Get-ZlcToolchainGaps)
if ($gaps.Count) { throw "A release is built on a development machine: missing $($gaps -join ', '). Run tools\dev_setup.ps1." }
$dirty = @(& git -C $root status --porcelain -- @ZlcSourceSpec)
if ($dirty.Count) { throw "Commit or discard these source changes first, so the release is built from a commit:`n$($dirty -join "`n")" }
$stamp = Get-ZlcSourceStamp
if (-not $stamp) { throw 'The source stamp needs git and a git checkout.' }
$commit = (& git -C $root rev-parse HEAD).Trim()
# Today's date, numbered after a release made earlier the same day.
$today = Get-Date -Format 'yyyy.M.d'
$previous = if (Test-Path -LiteralPath $record) { "$((Get-Content -LiteralPath $record -Raw | ConvertFrom-Json).version)" } else { '' }
$version = "$today.$(if ($previous -match "^$([regex]::Escape($today))\.(\d+)$") { [int]$Matches[1] + 1 } else { 1 })"

$built = Get-ZlcDevProducts
$complete = -not @($ZlcProductNames | Where-Object { -not (Test-Path -LiteralPath (Join-Path $built $_)) }).Count
if (-not ($complete -and (Get-ZlcProductsStamp $built) -eq $stamp)) { $built = Invoke-ZlcBuild $stamp }
if ((Get-ZlcSourceStamp) -ne $stamp) { throw 'Rust sources changed during the build. Commit the intended sources and build again before publishing.' }
# A release names no folder of the machine it was built on (dev.ps1 remaps every source path).
$machine = @((Get-ZlcCheckout), $env:USERPROFILE, (Get-ZlcToolsRoot)) | Where-Object { $_ } | ForEach-Object { $_.TrimEnd('\') }
foreach ($name in $ZlcProductNames) {
    $bytes = [IO.File]::ReadAllBytes((Join-Path $built $name))
    $text = [Text.Encoding]::GetEncoding(28591).GetString($bytes) + "`n" + [Text.Encoding]::Unicode.GetString($bytes) + "`n" +
            [Text.Encoding]::Unicode.GetString($bytes, 1, $bytes.Length - 1)
    foreach ($path in $machine) {
        if ($text.IndexOf($path, [StringComparison]::OrdinalIgnoreCase) -ge 0) { throw "$name names $path; a release carries no machine path." }
    }
}

# What the release holds, as path in it -> source file: the engine in engine\, zlc-mcp in ai\.
# The four programs at the checkout's root (one launcher, named for its mode) are in git, not in it.
$files = [ordered]@{}
foreach ($name in $ZlcEngineNames) { $files["engine\$name"] = Join-Path $built $name }
$files['ai\zlc-mcp.exe'] = Join-Path $built 'zlc-mcp.exe'
$atom = Join-Path $root 'atom_workbench.exe'
if (Test-Path -LiteralPath (Join-Path $root 'apps\atom-workbench\package.json')) {
    if (-not (Test-Path -LiteralPath $atom)) { throw 'Build Atom Workbench first: bin\scripts\build_atom_workbench.bat' }
    $files['engine\atom_workbench.exe'] = $atom
}
if ((Get-ZlcSourceStamp) -ne $stamp) { throw 'Rust sources changed before staging the release.' }

# The archive of those files, assembled beside it, then unpacked as fetch_engine.ps1 does into
# exactly those files.
$parts = @('engine', 'ai')
$asset = "zlc-engine-$version.tar.xz"
$archive = Join-Path $archives $asset
$assembled = "$archive.files"
$unpacked = "$archive.check"
foreach ($old in $archive, $assembled, $unpacked) { if (Test-Path -LiteralPath $old) { Remove-Item -LiteralPath $old -Recurse -Force } }
foreach ($relative in $files.Keys) {
    $target = Join-Path $assembled $relative
    New-Item -ItemType Directory -Force -Path (Split-Path -Parent $target) | Out-Null
    Copy-Item -LiteralPath $files[$relative] -Destination $target
}
Set-Content -LiteralPath (Join-Path $assembled 'engine\SOURCE') -Value @("source $stamp", "commit $commit", "version $version") -Encoding ascii
Write-Host "Packing $asset ..."
& (Get-ZlcSciencePython) -I (Join-Path $PSScriptRoot 'release_archive.py') $archive $assembled @parts
if ($LASTEXITCODE -ne 0) { throw 'tools\release_archive.py could not pack the release.' }
# Each file of the folders as "<part>\<path> <sha256>", in order.
function Get-Listing([string]$Folder) {
    @(foreach ($part in $parts) {
        $top = Join-Path $Folder $part
        foreach ($item in Get-ChildItem -LiteralPath $top -Recurse -File) {
            "$part\$($item.FullName.Substring($top.Length + 1)) $((Get-FileHash -LiteralPath $item.FullName -Algorithm SHA256).Hash)"
        }
    }) | Sort-Object
}
Add-Type -Path (Join-Path $PSScriptRoot 'tar_xz.cs')
try {
    [ZlcTarXz]::Extract($archive, $unpacked)
    if ((@(Get-Listing $unpacked) -join "`n") -ne (@(Get-Listing $assembled) -join "`n")) { throw "$archive does not unpack to the files it was packed from." }
}
finally { Remove-Item -LiteralPath $assembled, $unpacked -Recurse -Force -ErrorAction SilentlyContinue }
if ((Get-ZlcSourceStamp) -ne $stamp) { throw 'Rust sources changed before recording the release.' }
$release = [ordered]@{ version = $version; tag = "v$version"; source = $stamp; commit = $commit
                       asset = [ordered]@{ name = $asset; size = (Get-Item -LiteralPath $archive).Length; sha256 = (Get-FileHash -LiteralPath $archive -Algorithm SHA256).Hash.ToLowerInvariant() } }
Set-Content -LiteralPath $record -Value ($release | ConvertTo-Json -Depth 3) -Encoding ascii
Write-Host "Release v${version}: $($files.Count) files from $commit (sources $stamp), $archive ($([math]::Round($release.asset.size / 1MB, 1)) MB)."

# This computer runs the release as any lab PC does: now, or when the four programs next start if one runs.
New-Item -ItemType Directory -Force -Path (Get-ZlcDownloads) | Out-Null
Copy-Item -LiteralPath $archive -Destination (Get-ZlcDownloads)
& powershell.exe -NoProfile -ExecutionPolicy Bypass -File (Join-Path $PSScriptRoot 'fetch_engine.ps1')
if ($LASTEXITCODE -ne 0) { Write-Host 'The release is made, but not in place on this computer: tools\fetch_engine.ps1 puts it there.' }

$paths = @('bin/release.json')
$message = "Release v${version}: installer assets from $($commit.Substring(0, 12)) (bin\release.json)"
if ($NoCommit) {
    Write-Host 'Not committed (-NoCommit). The commit would be:'
    Write-Host "  git add -- $($paths -join ' ')"
    Write-Host "  git commit -m `"$message`" -- $($paths -join ' ')"
    return
}
& git -C $root add -- @paths
if ($LASTEXITCODE -ne 0) { throw 'git add failed.' }
& git -C $root commit -m $message -- @paths
if ($LASTEXITCODE -ne 0) { throw 'git commit failed.' }
Write-Host "Committed. Push it, then publish the archive: bin\scripts\build_release.bat --publish"
