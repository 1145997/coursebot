param(
    [Parameter(Mandatory = $true)][string]$Label,
    [string]$Python = "python"
)
$ErrorActionPreference = "Stop"
Set-Location $PSScriptRoot

if ($Label -notmatch '^[A-Za-z0-9.-]+$') { throw "Invalid label" }
if (-not (Test-Path -LiteralPath "CourseBot.spec")) { throw "CourseBot.spec not found" }

$pythonPath = $null
if (Test-Path -LiteralPath $Python -PathType Leaf) {
    $pythonPath = (Resolve-Path -LiteralPath $Python).Path
} else {
    $pythonCommand = Get-Command $Python -ErrorAction SilentlyContinue
    if ($pythonCommand) { $pythonPath = $pythonCommand.Source }
}
if (-not $pythonPath) { throw "Python executable not found: $Python" }

$autoRoot = Join-Path $PSScriptRoot "release\auto"
$target = Join-Path $autoRoot $Label
$distRoot = Join-Path $PSScriptRoot "dist\auto-$Label"
$buildRoot = Join-Path $PSScriptRoot "build\auto-$Label"
$buildLog = Join-Path $autoRoot "$Label-build.log"

if (Test-Path -LiteralPath $target) { throw "Auto build already exists: $target" }
New-Item -ItemType Directory -Path $autoRoot -Force | Out-Null

Write-Host "Building auto package $Label..."
$ErrorActionPreference = "Continue"
& $pythonPath -m PyInstaller --noconfirm --clean --distpath $distRoot --workpath $buildRoot CourseBot.spec *> $buildLog
$buildExitCode = $LASTEXITCODE
$ErrorActionPreference = "Stop"
if ($buildExitCode -ne 0) {
    Get-Content -LiteralPath $buildLog -Tail 40
    throw "PyInstaller failed with exit code $buildExitCode"
}

$builtApp = Join-Path $distRoot "CourseBot"
if (-not (Test-Path -LiteralPath (Join-Path $builtApp "CourseBot.exe"))) {
    throw "CourseBot.exe not found"
}
Move-Item -LiteralPath $builtApp -Destination $target
Remove-Item -LiteralPath $buildRoot -Recurse -Force -ErrorAction SilentlyContinue
Remove-Item -LiteralPath $distRoot -Recurse -Force -ErrorAction SilentlyContinue
Write-Host "Ready: $target"
