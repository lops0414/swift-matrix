param([string]$Root = (Split-Path -Parent $PSScriptRoot))

$files = @(Get-ChildItem "$Root/include/np" -Recurse -Filter *.hpp) +
         @(Get-ChildItem "$Root/cmaes/include/libcmaes" -Recurse -Include *.hpp,*.h)
$text = ($files | ForEach-Object { [System.IO.File]::ReadAllText($_.FullName) }) -join "`n"

function Skip-Template([string]$s) {
    $i = 0
    while ($i -lt $s.Length -and [char]::IsWhiteSpace($s[$i])) { ++$i }
    if ($i + 8 -gt $s.Length -or $s.Substring($i, 8) -ne 'template') { return $s.Substring($i) }
    while ($i -lt $s.Length -and $s[$i] -ne '<') { ++$i }
    $depth = 0
    for (; $i -lt $s.Length; ++$i) {
        if ($s[$i] -eq '<') { ++$depth }
        elseif ($s[$i] -eq '>') { --$depth; if ($depth -eq 0) { ++$i; break } }
    }
    return $s.Substring($i)
}

$entities = New-Object System.Collections.Generic.HashSet[string]
$idx = 0
while (($idx = $text.IndexOf('export', $idx)) -ge 0) {
    $lineStart = $idx
    while ($lineStart -gt 0 -and ($text[$lineStart - 1] -eq ' ' -or $text[$lineStart - 1] -eq "`t")) { --$lineStart }
    if ($lineStart -gt 0 -and $text[$lineStart - 1] -ne "`n") { $idx += 6; continue }
    $s = $text.Substring($idx + 6)
    $s = Skip-Template $s
    $s = $s.TrimStart()
    $s = $s -replace '^(inline|constexpr|static)\s+', ''
    $s = $s.TrimStart()
    if ($s -match '^namespace\s+(?:np::)?([A-Za-z_]\w*)') { [void]$entities.Add($Matches[1]); $idx += 6; continue }
    if ($s -match '^(?:extern\s+)?template\b') { $idx += 6; continue } # explicit instantiation
    if ($s -match '^(struct|class|enum\s+class|enum|using)\s+(?:alignas\([^)]*\)\s+)?([A-Za-z_]\w*)') {
        [void]$entities.Add($Matches[2]); $idx += 6; continue
    }
    # function: identifier immediately before first top-level '('
    $depth = 0; $paren = -1
    for ($j = 0; $j -lt $s.Length; ++$j) {
        if ($s[$j] -eq '<') { ++$depth }
        elseif ($s[$j] -eq '>') { --$depth }
        elseif ($depth -eq 0 -and $s[$j] -eq '(') { $paren = $j; break }
        elseif ($depth -eq 0 -and $s[$j] -eq ';') { break }
    }
    if ($paren -gt 0) {
        $head = $s.Substring(0, $paren).TrimEnd()
        if ($head -match '([A-Za-z_]\w*)\s*$') {
            $name = $Matches[1]
            if ($name -notin @('decltype','requires','np','operator','return','sizeof','noexcept','auto','eval','avx2')) { [void]$entities.Add($name) }
        }
    }
    $idx += 6
}

$entities | Sort-Object