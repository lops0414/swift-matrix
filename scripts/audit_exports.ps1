param([string]$Root = (Split-Path -Parent $PSScriptRoot))

$ErrorActionPreference = 'Stop'
$root = if ([string]::IsNullOrWhiteSpace($Root)) { (Get-Location).Path } else { $Root }
$scriptDir = if ([string]::IsNullOrWhiteSpace($PSScriptRoot)) { Join-Path $root 'scripts' } else { $PSScriptRoot }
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

$nsExports = @(Select-String -Path $allFiles -Pattern '^\s*export\s+namespace\s+' -ErrorAction SilentlyContinue | Where-Object { $_.Line -notmatch 'np::compat|np::execution|cma = libcmaes' })
if ($nsExports.Count -gt 0) { $nsExports | ForEach-Object { Fail "unexpected exported namespace: $($_.Path):$($_.LineNumber): $($_.Line.Trim())" } } else { Pass 'only np::compat / np::execution namespaces exported' }

$exportCount = @(Select-String -Path $allFiles -Pattern '^\s*export\s+' -ErrorAction SilentlyContinue).Count
Write-Host "INFO: export declarations = $exportCount"

# ---------------------------------------------------------------------------
# Bidirectional export/manifest consistency (strict B).
# ---------------------------------------------------------------------------
$extractorPath = Join-Path $scriptDir 'extract_exports.ps1'
if (-not (Test-Path $extractorPath)) {
    Fail "extractor missing: $extractorPath"
}
else {
    # Run the extractor from source so the audit works under Restricted
    # execution policy as well.
    $extractorSource = Get-Content $extractorPath -Raw
    $exported = @(& ([scriptblock]::Create($extractorSource)) -Root $root)
    $exportedSet = [System.Collections.Generic.HashSet[string]]::new([System.StringComparer]::Ordinal)
    foreach ($name in $exported) { [void]$exportedSet.Add($name) }

    $manifest = [System.Collections.Generic.HashSet[string]]::new([System.StringComparer]::Ordinal)
    $docLines = Get-Content "$root/docs/MODULE_PUBLIC_API.md"
    $inEnumSection = $false
    foreach ($line in $docLines) {
        if ($line -match '^\s*<!--\s*manifest:end\s*-->') { break }
        if ($line -match '^\s*<!--\s*enum:start\s*-->') { $inEnumSection = $true; continue }
        if ($line -match '^\s*<!--\s*enum:end\s*-->') { $inEnumSection = $false; continue }
        if ($line -notmatch '^\s*-\s+') { continue }
        foreach ($match in [regex]::Matches($line, '`([^`]+)`')) {
            $raw = $match.Groups[1].Value.Trim()
            # Drop template parameter lists: np::Mat<T> -> np::Mat.
            $name = [regex]::Replace($raw, '<.*$', '').Trim()
            if ($name -cmatch '^(np|libcmaes)::[A-Za-z_]\w*$' -or
                $name -ceq 'cma' -or
                ($inEnumSection -and $name -cmatch '^[A-Za-z_]\w*$')) {
                [void]$manifest.Add($name)
            }
        }
    }

    $extra = @($exportedSet | Where-Object { -not $manifest.Contains($_) } | Sort-Object)
    $missing = @($manifest | Where-Object { -not $exportedSet.Contains($_) } | Sort-Object)

    Write-Host "INFO: exported entities = $($exportedSet.Count)"
    Write-Host "INFO: manifest entities = $($manifest.Count)"
    if ($extra.Count -gt 0) {
        Fail "entities exported but absent from docs/MODULE_PUBLIC_API.md ($($extra.Count))"
        $extra | ForEach-Object { Write-Host "  EXTRA: $_" -ForegroundColor Yellow }
    }
    else { Pass 'no EXTRA exported entities' }
    if ($missing.Count -gt 0) {
        Fail "entities listed in docs/MODULE_PUBLIC_API.md but not exported ($($missing.Count))"
        $missing | ForEach-Object { Write-Host "  MISSING: $_" -ForegroundColor Yellow }
    }
    else { Pass 'no MISSING exported entities' }
}

if ($failed) { exit 1 }
Write-Host 'ALL EXPORT AUDITS PASSED' -ForegroundColor Green
exit 0