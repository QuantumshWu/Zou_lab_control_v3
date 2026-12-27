# Offline test of tools\fetch_engine.ps1's swap: a temporary bin, and a small program of its own that runs from it.
$ErrorActionPreference = 'Stop'
function Assert($Condition, [string]$Message) { if (-not $Condition) { throw $Message } }

$parseErrors = $null; $tokens = $null
$ast = [Management.Automation.Language.Parser]::ParseFile((Join-Path $PSScriptRoot '..\fetch_engine.ps1'), [ref]$tokens, [ref]$parseErrors)
Assert (-not $parseErrors.Count) 'fetch_engine must parse under Windows PowerShell 5.1'
foreach ($name in @('Test-InUse', 'Remove-Folder', 'Remove-Aside', 'Invoke-Swap')) {
    $definition = $ast.Find({ param($node) $node -is [Management.Automation.Language.FunctionDefinitionAst] -and $node.Name -eq $name }, $true)
    Invoke-Expression $definition.Extent.Text
}
function Sync-AtomWorkbench { $true }

$bin = Join-Path ([IO.Path]::GetTempPath()) ('zlc-installer-swap-' + [Guid]::NewGuid().ToString('N'))
$engine = Join-Path $bin 'engine'
$next = Join-Path $bin 'engine.next'
$parts = @('engine', 'ai')
$staged = 'release'
$current = { param($facts) $facts -eq 'release' }
$running = @()
# A release: each folder with its program and a file that names it.
function New-Parts([string]$Folder, [string]$Release) {
    foreach ($part in @{ engine = 'zlc-desktop.exe'; ai = 'zlc-mcp.exe' }.GetEnumerator()) {
        $made = New-Item -ItemType Directory -Path (Join-Path $Folder $part.Key) -Force
        Copy-Item -LiteralPath $fixture -Destination (Join-Path $made.FullName $part.Value)
        Set-Content -LiteralPath (Join-Path $made.FullName 'RELEASE') -Value $Release
    }
}
function Get-Release([string]$Part) { Get-Content -LiteralPath (Join-Path (Join-Path $bin $Part) 'RELEASE') }
# Runs until its stdin ends.
function Start-Fixture([string]$File) {
    $start = New-Object Diagnostics.ProcessStartInfo $File
    $start.UseShellExecute = $false; $start.CreateNoWindow = $true; $start.RedirectStandardInput = $true; $start.RedirectStandardOutput = $true
    $process = [Diagnostics.Process]::Start($start)
    $script:running += $process
    Assert ($process.StandardOutput.ReadLine() -eq 'runs') 'The fixture runs'
    $process
}
function Stop-Fixture($Process) { $Process.StandardInput.Close(); Assert ($Process.WaitForExit(5000)) 'The fixture ends' }
function Get-Aside { @(Get-ChildItem -LiteralPath $bin -Directory -Filter '*.old*') }

New-Item -ItemType Directory -Path $bin | Out-Null
try {
    $fixture = Join-Path $bin 'fixture.exe'
    Add-Type -OutputAssembly $fixture -OutputType ConsoleApplication -TypeDefinition 'using System; public class InstallerSwapFixture { public static void Main() { Console.WriteLine("runs"); Console.In.ReadToEnd(); } }'

    New-Parts $bin 'first'
    New-Parts $next 'second'
    $client = Start-Fixture (Join-Path $bin 'ai\zlc-mcp.exe')
    $program = Start-Fixture (Join-Path $engine 'zlc-desktop.exe')
    Assert (-not (Invoke-Swap 0)) 'A program that runs from the engine holds the update up'
    Assert ((Get-Release 'engine') -eq 'first' -and (Get-Release 'ai') -eq 'first' -and -not (Get-Aside).Count) 'Then both folders stay as they are'
    Stop-Fixture $program

    $watch = [Diagnostics.Stopwatch]::StartNew()
    Assert (Invoke-Swap 10) "An AI client's program holds nothing up"
    Assert ($watch.Elapsed.TotalSeconds -lt 5) 'Nor is it waited for'
    Assert ((Get-Release 'engine') -eq 'second' -and (Get-Release 'ai') -eq 'second' -and -not (Test-Path -LiteralPath $next)) 'Both are the new release'
    Assert (-not $client.HasExited -and (Get-Aside).Count -eq 1) 'It runs on from the folder put aside'

    New-Parts $next 'third'
    $second = Start-Fixture (Join-Path $bin 'ai\zlc-mcp.exe')
    Assert ((Invoke-Swap 0) -and (Get-Release 'ai') -eq 'third' -and (Get-Aside).Count -eq 2) 'A second client, a release later'
    Stop-Fixture $client; Stop-Fixture $second
    New-Parts $next 'fourth'
    Assert ((Invoke-Swap 0) -and (Get-Release 'engine') -eq 'fourth' -and -not (Get-Aside).Count) 'What was put aside goes with the next update'

    # What the script before this one left when a client ran: the client's folder alone.
    New-Parts $next 'fifth'
    [IO.Directory]::Delete((Join-Path $next 'engine'), $true)
    $program = Start-Fixture (Join-Path $engine 'zlc-desktop.exe')
    Assert ((Invoke-Swap 0) -and (Get-Release 'ai') -eq 'fifth' -and (Get-Release 'engine') -eq 'fourth') 'It goes in without the engine'
    Stop-Fixture $program

    New-Parts $next 'sixth'
    $staged = 'another'
    Assert ((Invoke-Swap 0) -and (Get-Release 'engine') -eq 'fourth' -and -not (Test-Path -LiteralPath $next)) 'A download for another release is dropped'
    'Swap tests passed.'
}
finally {
    foreach ($process in $running) { if (-not $process.HasExited) { $process.Kill(); $process.WaitForExit(5000) | Out-Null } }
    [IO.Directory]::Delete($bin, $true)
}
