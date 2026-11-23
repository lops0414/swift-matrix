$ErrorActionPreference = 'Stop'
$root = Split-Path -Parent $PSScriptRoot
$failed = $false

function Fail([string]$message) {
    Write-Host "FAIL: $message" -ForegroundColor Red
    $script:failed = $true
}

function Pass([string]$message) {
    Write-Host "PASS: $message" -ForegroundColor Green
}

$moduleFiles = @(Get-ChildItem "$root/include/np" -Recurse -Include *.hpp)
$cmaesFiles = @(Get-ChildItem "$root/cmaes/include/libcmaes" -Recurse -Include *.hpp,*.h)
$allFiles = @($moduleFiles | ForEach-Object { $_.FullName }) + @($cmaesFiles | ForEach-Object { $_.FullName })

if (Test-Path "$root/modules") { Fail 'modules/ exists' } else { Pass 'no modules/' }
if (Get-ChildItem $root -Recurse -Filter *.cppm -ErrorAction SilentlyContinue) { Fail '.cppm exists' } else { Pass 'no .cppm' }
if (Test-Path "$root/include/np/CMakeLists.txt") { Fail 'include/np/CMakeLists.txt exists' } else { Pass 'np.cmake single entry' }
if (-not (Test-Path "$root/include/np/np.cmake")) { Fail 'np.cmake missing' } else { Pass 'np.cmake exists' }

$forbidden = @(Select-String -Path $allFiles -Pattern 'NP_MODULE_PARTITION|export\s*\{\s*#include' -ErrorAction SilentlyContinue)
if ($forbidden.Count -gt 0) { $forbidden | ForEach-Object { Fail "$($_.Path):$($_.LineNumber): $($_.Line.Trim())" } } else { Pass 'no forbidden macros/export-include' }

$kernel = @(Select-String -Path $allFiles -Pattern 'namespace\s+kernel|np::kernel|libcmaes::kernel|namespace\s+detail' -ErrorAction SilentlyContinue)
if ($kernel.Count -gt 0) { $kernel | ForEach-Object { Fail "$($_.Path):$($_.LineNumber): $($_.Line.Trim())" } } else { Pass 'no kernel/detail namespaces' }

$libsvm = @(Select-String -Path $allFiles -Pattern '#include\s*[<"]libsvm' -ErrorAction SilentlyContinue)
if ($libsvm.Count -gt 0) { $libsvm | ForEach-Object { Fail "libsvm include: $($_.Path):$($_.LineNumber)" } } else { Pass 'no libsvm include' }

$publicDoc = Get-Content "$root/docs/MODULE_PUBLIC_API.md" -Raw
foreach ($required in @('np::Mat', 'np::eigen_selfadjoint_exact', 'libcmaes::CMARunner', 'libcmaes::RankingSVM')) {
    if ($publicDoc -notmatch [regex]::Escape($required)) { Fail "public API list missing $required" }
}
if (-not $failed) { Pass 'public API list key entries present' }

$exportBlocks = @(Select-String -Path $allFiles -Pattern '^\s*export\s*\{' -ErrorAction SilentlyContinue)
if ($exportBlocks.Count -gt 0) { $exportBlocks | ForEach-Object { Fail "export block: $($_.Path):$($_.LineNumber)" } } else { Pass 'no export blocks' }

$nsExports = @(Select-String -Path $allFiles -Pattern '^\s*export\s+namespace\s+' -ErrorAction SilentlyContinue | Where-Object { $_.Line -notmatch 'np::compat|cma = libcmaes' })
if ($nsExports.Count -gt 0) { $nsExports | ForEach-Object { Fail "unexpected exported namespace: $($_.Path):$($_.LineNumber): $($_.Line.Trim())" } } else { Pass 'only np::compat namespace exported' }

$exportCount = @(Select-String -Path $allFiles -Pattern '^\s*export\s+' -ErrorAction SilentlyContinue).Count
Write-Host "INFO: export declarations = $exportCount"

if ($failed) { exit 1 }
Write-Host 'ALL EXPORT AUDITS PASSED' -ForegroundColor Green
exit 0