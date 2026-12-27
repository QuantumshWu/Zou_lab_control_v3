param(
    # installation.exe's check: one JSON line -- the release this checkout names (bin\release.json),
    # the engine in bin\engine, and how they relate. Nothing changes.
    [switch]$Status,
    # installation.exe's online check: two JSON lines -- the newest release published on GitHub,
    # whether it is newer than this checkout's (a short timeout), and how this checkout stands
    # against the branch it actually follows, after a bounded git fetch (the
    # working tree is not touched).
    [switch]$Latest,
    # Bring this checkout up to the branch it follows on GitHub: a fetch and a fast-forward only,
    # refused (nothing changed) when this checkout has commits of its own or local edits to files
    # the update changes, saying why. installation.exe runs it before the program step unless GitHub
    # is known to have nothing newer.
    [switch]$Pull,
    # Only put a downloaded engine (bin\engine.next) in place, waiting up to this many seconds for
    # the programs running from bin to end (the four programs' first step).
    [int]$Swap = -1,
    # Print what would be downloaded and where, and change nothing.
    [switch]$DryRun,
    # The program that asked (the four programs' bootstrap), named first.
    [string]$For = '',
    # A failure waits for Enter (the bootstrap's own console window).
    [switch]$Pause
)
# The engine a lab PC runs -- bin\engine (zlc-desktop, zlc-pulse-server, the page) and bin\ai
# (zlc-mcp) -- is not in git: bin\release.json names the release this checkout was released with
# (version, tag, the source stamp and commit it was built from, the asset's name, size and
# sha256), and this script puts that release in place. It downloads the asset from the GitHub
# release (ZLC_RELEASES names another server with the same paths), checks its size and sha256,
# unpacks the .tar.xz (tools\tar_xz.cs: Windows' own tar.exe and .NET have no xz decoder on every
# lab PC) beside the live engine (bin\engine.next, renamed in only once whole) and swaps it in
# by renaming: the live folders aside, the new ones in. While a program runs from bin\engine
# nothing is replaced: the download waits in bin\engine.next until the four programs next start.
# What an AI client runs from bin\ai holds nothing up.
$ErrorActionPreference = 'Stop'
trap { Write-Host (Protect-ZlcNetworkText "ERROR: $($_.Exception.Message)"); if ($Pause) { Read-Host 'Press Enter to close' | Out-Null }; exit 1 }
. (Join-Path $PSScriptRoot 'tools_root.ps1')
. (Join-Path $PSScriptRoot 'network.ps1')
$root = Get-ZlcCheckout
$bin = Join-Path $root 'bin'
$record = Join-Path $bin 'release.json'
$engine = Get-ZlcReleaseProducts
$next = Join-Path $bin 'engine.next'
$parts = @('engine', 'ai')
$releases = if ($env:ZLC_RELEASES) { $env:ZLC_RELEASES.TrimEnd('/') } else { "https://github.com/$ZlcRepository/releases" }

# A release's identity as a SOURCE file states it (source, commit, version), or $null.
function Read-Source([string]$File) {
    if (-not (Test-Path -LiteralPath $File)) { return $null }
    $facts = [ordered]@{ source = $null; commit = $null; version = $null }
    foreach ($line in Get-Content -LiteralPath $File) { if ($line -match '^(source|commit|version) (\S+)$') { $facts[$Matches[1]] = $Matches[2] } }
    if ($facts.source) { [pscustomobject]$facts } else { $null }
}
function Get-Version([string]$Text) { $parsed = $null; if ([version]::TryParse("$Text", [ref]$parsed)) { $parsed } else { $null } }
# Whether a program runs from this folder: a running executable cannot be opened for writing.
function Test-InUse([string]$Folder) {
    foreach ($file in @(Get-ChildItem -LiteralPath $Folder -Filter '*.exe' -File -ErrorAction SilentlyContinue)) {
        try { [IO.File]::Open($file.FullName, 'Open', 'ReadWrite', 'None').Dispose() } catch { return $true }
    }
    $false
}
function Remove-Folder([string]$Folder) { if (Test-Path -LiteralPath $Folder) { [IO.Directory]::Delete($Folder, $true) } }
# The folders put aside by a swap (<part>.old-<n>): one a program still runs from stays until a later swap.
function Remove-Aside {
    foreach ($part in $parts) {
        foreach ($old in @(Get-ChildItem -LiteralPath $bin -Directory -Filter "$part.old*")) { try { Remove-Folder $old.FullName } catch {} }
    }
}

$expected = if (Test-Path -LiteralPath $record) { Get-Content -LiteralPath $record -Raw | ConvertFrom-Json } else { $null }
$installed = if (Test-ZlcProducts $engine) { Read-Source (Join-Path $engine 'SOURCE') } else { $null }
# What bin\engine.next holds: its SOURCE is the release's (copied there when it was staged).
$staged = Read-Source (Join-Path $next 'SOURCE')
$current = { param($facts) $facts -and $expected -and $facts.source -eq $expected.source -and $facts.version -eq $expected.version }

# Keep the independently runnable tool at the checkout root after an engine
# update. Older engine archives do not contain it and keep their old behavior.
function Sync-AtomWorkbench {
    # Replacing a running Atom Workbench leaves the old file as atom_workbench.exe~RF*.TMP: gone once it ended.
    Get-ChildItem -LiteralPath $root -Filter 'atom_workbench.exe~RF*.TMP' -File -ErrorAction SilentlyContinue |
        ForEach-Object { Remove-Item -LiteralPath $_.FullName -Force -ErrorAction SilentlyContinue }
    $source = Join-Path $engine 'atom_workbench.exe'
    if (-not (Test-Path -LiteralPath $source -PathType Leaf)) { return $true }
    $destination = Join-Path $root 'atom_workbench.exe'
    if ((Test-Path -LiteralPath $destination -PathType Leaf) -and
        (Get-FileHash -LiteralPath $source -Algorithm SHA256).Hash -eq (Get-FileHash -LiteralPath $destination -Algorithm SHA256).Hash) { return $true }
    $temporary = Join-Path $bin 'atom_workbench.next.exe'
    Copy-Item -LiteralPath $source -Destination $temporary -Force
    try {
        # No backup: [NullString]::Value, since PowerShell passes $null to a string parameter as "".
        if (Test-Path -LiteralPath $destination) { [IO.File]::Replace($temporary, $destination, [NullString]::Value) }
        else { [IO.File]::Move($temporary, $destination) }
        return $true
    } catch {
        $reason = $_.Exception.GetBaseException()
        # A sharing violation (0x20) is a running Atom Workbench; anything else is said as it is.
        if ($reason -is [IO.IOException] -and ($reason.HResult -band 0xFFFF) -eq 32) {
            Write-Host 'Atom Workbench is still running: close it and start installation.exe again to finish its update.'
        } else { Write-Host "Atom Workbench was not updated: $($reason.Message)" }
        return $false
    }
}

function Test-AtomWorkbenchCurrent {
    $source = Join-Path $engine 'atom_workbench.exe'
    if (-not (Test-Path -LiteralPath $source -PathType Leaf)) { return $true }
    $destination = Join-Path $root 'atom_workbench.exe'
    (Test-Path -LiteralPath $destination -PathType Leaf) -and
        (Get-FileHash -LiteralPath $source -Algorithm SHA256).Hash -eq (Get-FileHash -LiteralPath $destination -Algorithm SHA256).Hash
}

# Put bin\engine.next in place, folder by folder: the live one renamed aside, the new one renamed
# in, so each folder is always whole. A program that runs from bin\engine reads more from it as it
# goes on: it is given up to $Seconds to end, else both folders stay as they are, of one release,
# and their replacements in bin\engine.next. bin\ai is one file, read whole when an AI client starts
# it: it goes aside while it runs, and the client's next start is the new one. A download for
# another release is dropped. True when nothing is left to put in place.
function Invoke-Swap([int]$Seconds) {
    if (-not (Test-Path -LiteralPath $next)) { return (Sync-AtomWorkbench) }
    if (-not (& $current $staged)) { Remove-Folder $next; return $true }
    if (Test-Path -LiteralPath (Join-Path $next 'engine')) {
        $deadline = (Get-Date).AddSeconds($Seconds)
        while (Test-InUse $engine) { if ((Get-Date) -ge $deadline) { return $false }; Start-Sleep -Milliseconds 250 }
    }
    foreach ($part in $parts) {
        $new = Join-Path $next $part
        if (-not (Test-Path -LiteralPath $new)) { continue }
        $live = Join-Path $bin $part
        $old = "$live.old-$([Guid]::NewGuid().ToString('N').Substring(0, 8))"
        if (Test-Path -LiteralPath $live) { [IO.Directory]::Move($live, $old) }
        try { [IO.Directory]::Move($new, $live) }
        catch { if (Test-Path -LiteralPath $old) { [IO.Directory]::Move($old, $live) }; throw }
    }
    Remove-Aside
    if (-not (Sync-AtomWorkbench)) { return $false }
    Remove-Folder $next
    $true
}

# git: on PATH, else GitHub Desktop's own (the newest app-* of this user), else Git for Windows.
function Find-Git {
    $found = (Get-Command git.exe -ErrorAction SilentlyContinue).Source
    if ($found) { return $found }
    $desktop = Join-Path $env:LOCALAPPDATA 'GitHubDesktop'
    $bundled = @(Get-ChildItem -LiteralPath $desktop -Directory -Filter 'app-*' -ErrorAction SilentlyContinue |
        Sort-Object { Get-Version ($_.Name -replace '^app-', '') } -Descending |
        ForEach-Object { Join-Path $_.FullName 'resources\app\git\cmd\git.exe' } | Where-Object { Test-Path -LiteralPath $_ })
    if ($bundled.Count) { return $bundled[0] }
    foreach ($base in @($env:ProgramFiles, ${env:ProgramFiles(x86)}, (Join-Path $env:LOCALAPPDATA 'Programs'))) {
        if ($base -and (Test-Path -LiteralPath (Join-Path $base 'Git\cmd\git.exe'))) { return (Join-Path $base 'Git\cmd\git.exe') }
    }
    $null
}

# git -C <checkout> <arguments>, never asking for credentials, ended after $Seconds: its exit code
# and its output lines (stdout, then stderr).
function Invoke-Git([string]$Git, [string[]]$Arguments, [int]$Seconds = 60, [string]$NetworkUrl = '', [switch]$SayNetwork, [string]$RemoteName = '') {
    $environment = @{ GIT_TERMINAL_PROMPT = '0'; GCM_INTERACTIVE = 'never' }
    if ($NetworkUrl -match '^https?://') {
        $policy = Get-ZlcProxyPolicy $NetworkUrl $Git $RemoteName
        if ($SayNetwork) { Write-Host "Network route: $($policy.Source) ($(if ($policy.Address) { 'proxy' } else { 'direct' }))." }
        Add-ZlcGitProxyEnvironment $environment $policy
        # Fail stalled transfers promptly, without making persistent git changes.
        $environment['GIT_HTTP_LOW_SPEED_LIMIT'] = '1'
        $environment['GIT_HTTP_LOW_SPEED_TIME'] = '30'
    }
    Invoke-ZlcCapturedProcess $Git (@('-C', $root) + $Arguments) $Seconds $environment
}

# Why a git command failed, as git said it: its lines up to its first fatal: or error: one (ssh's
# own reason comes before git's).
function Get-GitReason($Answer) {
    $said = foreach ($line in $Answer.Lines) { $line.Trim(); if ($line -match '^(fatal|error):') { break } }
    Protect-ZlcNetworkText (@($said) -join ' ')
}

# How this checkout stands against the branch it follows on GitHub, after fetching it: commits
# behind and ahead ($null: not learned), the local edits an update would overwrite, and whether a
# fast-forward can bring it up (pullable). 'why' says, in the operator's words, why it cannot; 'url'
# says where git fetched from. $Say: the fetch is announced first.
function Get-PullState([int]$Seconds, [switch]$Say) {
    $state = [ordered]@{ git = $null; branch = $null; upstream = $null; url = $null; behind = $null; ahead = $null; blocked = @(); pullable = $false; why = $null }
    $git = Find-Git
    if (-not $git) { $state.why = 'git was not found on this PC: pull with GitHub Desktop'; return $state }
    $state.git = $git
    $branch = Invoke-Git $git @('symbolic-ref', '--short', '-q', 'HEAD') 10
    if ($branch.Code -ne 0 -or -not $branch.Lines.Count) { $state.why = 'this checkout is on no branch: pull with GitHub Desktop'; return $state }
    $state.branch = $branch.Lines[0]
    $upstream = Invoke-Git $git @('rev-parse', '--abbrev-ref', '--symbolic-full-name', '@{u}') 10
    if ($upstream.Code -ne 0) { $state.why = "branch $($state.branch) follows no branch on GitHub: pull with GitHub Desktop"; return $state }
    $state.upstream = $upstream.Lines[0]
    $remoteAnswer = Invoke-Git $git @('config', "branch.$($state.branch).remote") 10
    if ($remoteAnswer.Code -ne 0 -or -not $remoteAnswer.Lines.Count) { $state.why = 'Could not read the tracked remote'; return $state }
    $remote = $remoteAnswer.Lines[0]
    $urlAnswer = Invoke-Git $git @('remote', 'get-url', $remote) 10
    if ($urlAnswer.Code -ne 0 -or -not $urlAnswer.Lines.Count) { $state.why = 'Could not read the tracked remote URL'; return $state }
    $url = $urlAnswer.Lines[0]
    $state.url = Protect-ZlcNetworkText $url
    if ($Say) { Write-Host "Git: $git"; Write-Host "Fetching $($state.url) (up to $Seconds s) ..." }
    $fetch = Invoke-Git $git @('fetch', '--quiet', $remote) $Seconds -NetworkUrl $url -SayNetwork:$Say -RemoteName $remote
    if ($fetch.Code -ne 0) { $state.why = "git could not fetch $($state.url): $(Get-GitReason $fetch); pull with GitHub Desktop"; return $state }
    $counts = Invoke-Git $git @('rev-list', '--left-right', '--count', 'HEAD...@{u}') 10
    if ($counts.Code -eq 0 -and "$($counts.Lines | Select-Object -First 1)" -match '^(\d+)\s+(\d+)$') { $state.ahead = [int]$Matches[1]; $state.behind = [int]$Matches[2] }
    else { $state.why = "git could not compare this checkout with $($state.upstream): $(Get-GitReason $counts)"; return $state }
    if ($state.behind -eq 0) { return $state }
    if ($state.ahead -gt 0) { $state.why = "this checkout has $($state.ahead) commit(s) of its own that GitHub does not: merge with GitHub Desktop"; return $state }
    # Local edits (staged, unstaged or new files) to paths the update changes would be overwritten.
    $incomingAnswer = Invoke-Git $git @('diff', '--name-only', 'HEAD', '@{u}') 10
    $localAnswer = Invoke-Git $git @('diff', '--name-only', 'HEAD') 10
    $newAnswer = Invoke-Git $git @('ls-files', '-o', '--exclude-standard') 10
    foreach ($answer in @($incomingAnswer, $localAnswer, $newAnswer)) {
        if ($answer.Code -ne 0) { $state.why = "Could not check local edits: $(Get-GitReason $answer)"; return $state }
    }
    $incoming = @($incomingAnswer.Lines)
    $local = @($localAnswer.Lines) + @($newAnswer.Lines)
    $state.blocked = @($incoming | Where-Object { $local -contains $_ })
    if ($state.blocked.Count) {
        $state.why = "local edits to $($state.blocked.Count) file(s) the update changes ($(($state.blocked | Select-Object -First 3) -join ', ')): commit or discard them first"
        return $state
    }
    $state.pullable = $true
    $state
}

if ($Swap -ge 0) {
    if (Invoke-Swap $Swap) { Write-Host 'Nothing waits to be put in place.' } else { Write-Host 'The downloaded program waits: a program still runs from bin\engine.' }
    return
}

if ($Status) {
    # A development machine runs what it builds from these sources (tools\desktop.ps1, build_release).
    $built = $null
    if (-not @(Get-ZlcToolchainGaps).Count) {
        $stamp = Get-ZlcSourceStamp
        $built = @($engine, (Get-ZlcDevProducts)) | Where-Object { $stamp -and (Test-ZlcProducts $_) -and (Get-ZlcProductsStamp $_) -eq $stamp } | Select-Object -First 1
    }
    $relation = if (-not $expected) { 'unreleased' }
        elseif ((& $current $installed) -and (Test-AtomWorkbenchCurrent)) { 'match' }
        elseif (& $current $staged) { 'staged' }
        elseif (& $current $installed) { 'other' }
        elseif ($built) { 'built' }
        elseif (-not $installed) { 'missing' }
        else {
            $have = Get-Version $installed.version; $want = Get-Version $expected.version
            if ($have -and $want -and $have -lt $want) { 'older' } elseif ($have -and $want -and $have -gt $want) { 'newer' } else { 'other' }
        }
    [ordered]@{ expected = $expected; installed = $installed; relation = $relation; built = $built } | ConvertTo-Json -Compress -Depth 4
    return
}

# Git and HTTP use the same destination-specific proxy precedence. No settings
# are persisted; a Windows system proxy fills only a missing git/env policy.
[Net.ServicePointManager]::SecurityProtocol = [Net.ServicePointManager]::SecurityProtocol -bor [Net.SecurityProtocolType]::Tls12

if ($Latest) {
    [ordered]@{ tag = $null; newer = $false; pull = [ordered]@{ behind = $null; fetching = $true } } | ConvertTo-Json -Compress -Depth 4
    # releases/latest answers with a redirect to releases/tag/<the newest tag>.
    $tag = $null
    try {
        $policy = Get-ZlcProxyPolicy "$releases/latest" (Find-Git)
        if ($policy.Address -match '^socks') {
            $location = (Invoke-ZlcSocksHttp "$releases/latest" $policy -Seconds 5 -HeadersOnly).Location
        } else {
            $request = New-ZlcWebRequest "$releases/latest" 5000 $policy
            $request.AllowAutoRedirect = $false
            $response = $request.GetResponse()
            try { $location = "$($response.Headers['Location'])" } finally { $response.Dispose() }
        }
        if ($location -match '/tag/([^/?#]+)$') { $tag = [Uri]::UnescapeDataString($Matches[1]) }
    } catch {}
    $newer = $tag -and $expected -and (Get-Version ($tag -replace '^v', '')) -gt (Get-Version $expected.version)
    # Only the configured upstream after a successful fetch determines branch state.
    $standing = Get-PullState 30
    # git could not say how this checkout stands (none, no branch it follows, a fetch that failed):
    # The window reports unknown when the fetch fails, never an inferred up-to-date result.
    [ordered]@{ tag = $tag; newer = [bool]$newer; pull = $standing } | ConvertTo-Json -Compress -Depth 4
    return
}

if ($Pull) {
    $state = Get-PullState 120 -Say
    if ($null -eq $state.behind) { throw $state.why }
    if ($state.behind -eq 0) { Write-Host "Up to date with $($state.upstream)."; return }
    $log = @((Invoke-Git $state.git @('log', '--oneline', '--no-decorate', '-n', '15', 'HEAD..@{u}') 30).Lines)
    Write-Host "$($state.upstream) on GitHub has $($state.behind) commit(s) this checkout does not:"
    $log | ForEach-Object { Write-Host "  $_" }
    if ($state.behind -gt $log.Count) { Write-Host "  ... and $($state.behind - $log.Count) more" }
    if (-not $state.pullable) { throw $state.why }
    if ($DryRun) { Write-Host 'Dry run -- a fast-forward would bring them in; nothing changed.'; return }
    $before = (Invoke-Git $state.git @('rev-parse', '--short', 'HEAD') 10).Lines | Select-Object -First 1
    $merge = Invoke-Git $state.git @('merge', '--ff-only', '--quiet', '@{u}') 300
    if ($merge.Code -ne 0) { throw "git could not fast-forward ($(Get-GitReason $merge)); nothing was changed" }
    $after = (Invoke-Git $state.git @('rev-parse', '--short', 'HEAD') 10).Lines | Select-Object -First 1
    Write-Host "Pulled: $before -> $after. The program step that follows installs the release this checkout now names."
    return
}

if ($For) {
    $Host.UI.RawUI.WindowTitle = "Zou lab control: the program for $For.exe"
    Write-Host "$For.exe needs the program of this checkout's release: this window puts it in place."
}
if (-not $expected) { throw "This checkout names no release ($record): on a development machine bin\scripts\build_release.bat makes one." }
$asset = $expected.asset
Write-Host "Release: v$($expected.version) (built from commit $($expected.commit.Substring(0, 12)))"
Write-Host "Program: $engine$(if ($installed) { " (now v$($installed.version), commit $("$($installed.commit)".Substring(0, [math]::Min(12, "$($installed.commit)".Length))))" } else { ' (none yet)' })"
$url = "$releases/download/$($expected.tag)/$($asset.name)"
$download = -not (& $current $installed) -and -not (& $current $staged)
if ($DryRun) {
    Write-Host ''
    Write-Host 'Dry run -- these steps would run:'
    if ($download) { Write-Host (Protect-ZlcNetworkText "  download $url ($([math]::Round($asset.size / 1MB, 1)) MB), check its size and sha256 $($asset.sha256), and extract it to $next") }
    if ((Test-Path -LiteralPath $next) -or $download) { Write-Host '  put bin\engine.next in place of bin\engine and bin\ai (now, or when the four programs next start if one runs from bin\engine)' }
    else { Write-Host '  nothing: the release is in place' }
    return
}
if ($download) {
    $local = if ($env:ZLC_V3_LOCAL) { $env:ZLC_V3_LOCAL } else { Join-Path $root '.local' }
    $downloads = Join-Path $local 'downloads'
    New-Item -ItemType Directory -Force -Path $downloads | Out-Null
    $archive = Join-Path $downloads $asset.name
    if (-not (Test-ZlcArchive $archive $asset)) {
    Write-Host (Protect-ZlcNetworkText "Downloading $url ($([math]::Round($asset.size / 1MB, 1)) MB) ...")
    $policy = Get-ZlcProxyPolicy $url (Find-Git)
    Write-Host "Network route: $($policy.Source) ($(if ($policy.Address) { 'proxy' } else { 'direct' }))."
    if ($policy.Address -match '^socks') {
        try { Invoke-ZlcSocksHttp $url $policy -Destination "$archive.part" -Seconds 300 }
        catch { Remove-Item -LiteralPath "$archive.part" -Force -ErrorAction SilentlyContinue; throw }
        $done = (Get-Item -LiteralPath "$archive.part").Length
    } else {
    $request = New-ZlcWebRequest $url 30000 $policy
    $done = Save-ZlcResponse ($request.GetResponse()) "$archive.part" $asset.size
    }
    $sha = (Get-FileHash -LiteralPath "$archive.part" -Algorithm SHA256).Hash.ToLowerInvariant()
    if ($done -ne $asset.size -or $sha -ne $asset.sha256) {
        Remove-Item -LiteralPath "$archive.part"
        throw "The download is not the release: $done bytes, sha256 $sha (wanted $($asset.size) bytes, $($asset.sha256))."
    }
    Move-Item -LiteralPath "$archive.part" -Destination $archive -Force
    Write-Host 'Checked: the size and sha256 are the release''s.'
    } else { Write-Host 'Using the already verified release archive.' }
    # Unpacked beside, checked, then renamed to bin\engine.next whole.
    Write-Host 'Unpacking ...'
    if (-not ('ZlcTarXz' -as [type])) { Add-Type -Path (Join-Path $PSScriptRoot 'tar_xz.cs') }
    $partial = "$next.partial"
    Remove-Folder $partial
    [ZlcTarXz]::Extract($archive, $partial)
    $unpacked = Join-Path $partial 'engine'
    if (-not ((Test-ZlcProducts $unpacked) -and (& $current (Read-Source (Join-Path $unpacked 'SOURCE'))))) {
        Remove-Folder $partial
        throw "The archive does not hold this release's engine (source $($expected.source))."
    }
    Copy-Item -LiteralPath (Join-Path $unpacked 'SOURCE') -Destination (Join-Path $partial 'SOURCE')
    Remove-Folder $next
    [IO.Directory]::Move($partial, $next)
    Remove-Item -LiteralPath $archive
    $staged = Read-Source (Join-Path $next 'SOURCE')
}
if (Invoke-Swap 0) { Write-Host "In place: v$($expected.version)." }
else { Write-Host "Downloaded v$($expected.version): a program still runs from bin\engine, so it goes in place when the four programs next start (close them, then start installation.exe)." }
