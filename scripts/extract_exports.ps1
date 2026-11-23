param([string]$Root = (Split-Path -Parent $PSScriptRoot))

# Extract the set of entities exported from the C++23 module interface.
#
# The extractor works on the header sources that are included by
# include/np/np_core.hpp.  Entities are reported with their outermost
# namespace qualifier (np::, libcmaes::) because nested implementation
# namespaces such as np::types / np::config are flattened by the module
# re-exports.  Anonymous global enums (libcmaes algorithm/error codes) are
# reported as global names.
#
# Rules implemented here:
#   * only namespace-scope `export` declarations count; class members inside
#     an exported class are not separate top-level entities;
#   * `export template<...>` may span lines and may be followed by a
#     `requires` clause;
#   * `using X = ...;` exports X, `using ns::X;` exports X;
#   * concepts, variable templates and exported constants are recognised;
#   * `export namespace np::compat { ... }` exports the whole namespace, so it
#     is reported once as np::compat and its members are not enumerated;
#   * operator overloads are attributes of their operand types, not named
#     top-level entities, so they are not listed.

$files = @(Get-ChildItem "$Root/include/np" -Recurse -Filter *.hpp) +
         @(Get-ChildItem "$Root/cmaes/include/libcmaes" -Recurse -Include *.hpp,*.h)

# Replace comments and string/char literals with spaces while preserving
# offsets and newlines.  This keeps brace counting and keyword scanning from
# being confused by documentation text.
function ConvertTo-CleanText([string]$text) {
    $sb = [System.Text.StringBuilder]::new($text.Length)
    $state = 'code'
    $i = 0
    while ($i -lt $text.Length) {
        $c = $text[$i]
        $next = if ($i + 1 -lt $text.Length) { $text[$i + 1] } else { [char]0 }
        switch ($state) {
            'code' {
                if ($c -eq '/' -and $next -eq '/') { [void]$sb.Append('  '); $i += 2; $state = 'line'; continue }
                if ($c -eq '/' -and $next -eq '*') { [void]$sb.Append('  '); $i += 2; $state = 'block'; continue }
                if ($c -eq '"') { [void]$sb.Append(' '); ++$i; $state = 'string'; continue }
                if ($c -eq "'") { [void]$sb.Append(' '); ++$i; $state = 'char'; continue }
                [void]$sb.Append($c); ++$i; continue
            }
            'line' {
                if ($c -eq "`n") { [void]$sb.Append($c); $state = 'code' } else { [void]$sb.Append(' ') }
                ++$i; continue
            }
            'block' {
                if ($c -eq '*' -and $next -eq '/') { [void]$sb.Append('  '); $i += 2; $state = 'code'; continue }
                if ($c -eq "`n") { [void]$sb.Append($c) } else { [void]$sb.Append(' ') }
                ++$i; continue
            }
            'string' {
                if ($c -eq '\' -and $i + 1 -lt $text.Length) { [void]$sb.Append('  '); $i += 2; continue }
                if ($c -eq '"') { [void]$sb.Append(' '); ++$i; $state = 'code'; continue }
                if ($c -eq "`n") { [void]$sb.Append($c) } else { [void]$sb.Append(' ') }
                ++$i; continue
            }
            'char' {
                if ($c -eq '\' -and $i + 1 -lt $text.Length) { [void]$sb.Append('  '); $i += 2; continue }
                if ($c -eq "'") { [void]$sb.Append(' '); ++$i; $state = 'code'; continue }
                if ($c -eq "`n") { [void]$sb.Append($c) } else { [void]$sb.Append(' ') }
                ++$i; continue
            }
        }
    }
    return $sb.ToString()
}

function Get-Word([string]$s, [int]$start) {
    $i = $start
    while ($i -lt $s.Length -and ([char]::IsLetterOrDigit($s[$i]) -or $s[$i] -eq '_')) { ++$i }
    return $s.Substring($start, $i - $start)
}

function Skip-Space([string]$s, [int]$start) {
    $i = $start
    while ($i -lt $s.Length -and [char]::IsWhiteSpace($s[$i])) { ++$i }
    return $i
}

# Skip a leading `template<...>` block, including nested angle brackets.
function Skip-Template([string]$s) {
    $i = Skip-Space $s 0
    if ($i + 8 -gt $s.Length -or $s.Substring($i, 8) -ne 'template') { return $s.Substring($i) }
    $j = $i + 8
    while ($j -lt $s.Length -and [char]::IsWhiteSpace($s[$j])) { ++$j }
    if ($j -ge $s.Length -or $s[$j] -ne '<') { return $s.Substring($i) }
    $depth = 0
    for (; $j -lt $s.Length; ++$j) {
        if ($s[$j] -eq '<') { ++$depth }
        elseif ($s[$j] -eq '>') { --$depth; if ($depth -eq 0) { ++$j; break } }
    }
    return $s.Substring($j)
}

# Skip a `requires ...` clause that occupies a whole line (the formatting used
# by the exported operator templates).
function Skip-RequiresLines([string]$s) {
    $t = $s.TrimStart()
    while ($t -match '^requires\b') {
        $nl = $t.IndexOf("`n")
        if ($nl -lt 0) { return '' }
        $t = $t.Substring($nl + 1).TrimStart()
    }
    return $t
}

function Remove-Modifiers([string]$s) {
    $t = $s.TrimStart()
    while ($t -match '^(inline|constexpr|consteval|constinit|static|extern|explicit|virtual|friend)\b') {
        $t = $t.Substring($Matches[0].Length).TrimStart()
    }
    return $t
}

# Return the last identifier in a declaration head.
function Get-LastIdentifier([string]$head) {
    if ($head -match '([A-Za-z_]\w*)\s*$') { return $Matches[1] }
    return $null
}

function Add-Entity($set, [string]$nsRoot, [string]$name) {
    if ([string]::IsNullOrWhiteSpace($name)) { return }
    if ($name -notmatch '^[A-Za-z_]\w*$') { return }
    if ($name -in @('operator', 'decltype', 'noexcept', 'sizeof', 'alignof', 'requires')) { return }
    if ([string]::IsNullOrWhiteSpace($nsRoot)) { [void]$set.Add($name) }
    else { [void]$set.Add("$nsRoot::$name") }
}

# Parse the declaration following `export` and return its entity name (or
# $null).  `nsRoot` is the outermost namespace currently open.
function Get-ExportedEntity([string]$s, [string]$nsRoot, $set) {
    $t = $s.TrimStart()
    if ($t -match '^(module|import)\b') { return }
    if ($t -match '^namespace\b') {
        # `export namespace cma = libcmaes;` exports the alias name.
        $rest = $t.Substring(9).TrimStart()
        $eq = $rest.IndexOf('=')
        $brace = $rest.IndexOf('{')
        $semi = $rest.IndexOf(';')
        if ($eq -ge 0 -and ($brace -lt 0 -or $eq -lt $brace) -and ($semi -lt 0 -or $eq -lt $semi)) {
            $alias = $rest.Substring(0, $eq).Trim()
            if ($alias -match '([A-Za-z_]\w*)\s*$') { [void]$set.Add($Matches[1]) }
        }
        else {
            $nameEnd = if ($brace -ge 0) { $brace } elseif ($semi -ge 0) { $semi } else { $rest.Length }
            $name = $rest.Substring(0, $nameEnd).Trim()
            if ($name -match '^[A-Za-z_]\w*(::[A-Za-z_]\w*)*$') { [void]$set.Add($name) }
        }
        return
    }

    $t = Skip-Template $t
    $t = Skip-RequiresLines $t
    $t = Remove-Modifiers $t
    if ([string]::IsNullOrWhiteSpace($t)) { return }

    if ($t -match '^using\b') {
        $rest = $t.Substring(5).TrimStart()
        if ($rest -match '^enum\b') { return }
        # Locate the end of the using declaration at angle/paren depth zero.
        $angle = 0; $paren = 0; $end = $rest.Length; $eq = -1
        for ($j = 0; $j -lt $rest.Length; ++$j) {
            $c = $rest[$j]
            if ($c -eq '<') { ++$angle }
            elseif ($c -eq '>') { if ($angle -gt 0) { --$angle } }
            elseif ($angle -eq 0 -and $c -eq '(') { ++$paren }
            elseif ($angle -eq 0 -and $c -eq ')') { if ($paren -gt 0) { --$paren } }
            elseif ($angle -eq 0 -and $paren -eq 0) {
                if ($c -eq '=' -and $eq -lt 0) { $eq = $j }
                elseif ($c -eq ';') { $end = $j; break }
            }
        }
        if ($eq -ge 0) {
            $name = Get-LastIdentifier $rest.Substring(0, $eq).Trim()
            Add-Entity $set $nsRoot $name
        }
        else {
            $decl = $rest.Substring(0, $end).Trim()
            if ($decl -match '([A-Za-z_]\w*)\s*$') { Add-Entity $set $nsRoot $Matches[1] }
        }
        return
    }

    if ($t -match '^typedef\b') {
        $end = $t.IndexOf(';')
        $decl = if ($end -ge 0) { $t.Substring(0, $end) } else { $t }
        $name = Get-LastIdentifier $decl
        Add-Entity $set $nsRoot $name
        return
    }

    if ($t -match '^enum\b') {
        $rest = $t.Substring(4).TrimStart()
        if ($rest -match '^(class|struct)\b') { $rest = $rest.Substring($Matches[1].Length).TrimStart() }
        # Named enum: the enum type is the exported entity.
        if ($rest -match '^([A-Za-z_]\w*)') {
            Add-Entity $set $nsRoot $Matches[1]
            return
        }
        # Anonymous enum at namespace scope: every enumerator is an exported
        # name (libcmaes algorithm selectors and optimizer error codes).
        $open = $rest.IndexOf('{')
        if ($open -lt 0) { return }
        $depth = 0; $bodyEnd = -1
        for ($j = $open; $j -lt $rest.Length; ++$j) {
            if ($rest[$j] -eq '{') { ++$depth }
            elseif ($rest[$j] -eq '}') { --$depth; if ($depth -eq 0) { $bodyEnd = $j; break } }
        }
        if ($bodyEnd -lt 0) { return }
        $body = $rest.Substring($open + 1, $bodyEnd - $open - 1)
        $depth = 0; $start = 0
        for ($j = 0; $j -le $body.Length; ++$j) {
            $c = if ($j -lt $body.Length) { $body[$j] } else { ',' }
            if ($c -eq '(' -or $c -eq '{' -or $c -eq '[') { ++$depth }
            elseif ($c -eq ')' -or $c -eq '}' -or $c -eq ']') { --$depth }
            elseif ($c -eq ',' -and $depth -eq 0) {
                $item = $body.Substring($start, $j - $start).Trim()
                if ($item -match '^([A-Za-z_]\w*)') { Add-Entity $set $nsRoot $Matches[1] }
                $start = $j + 1
            }
        }
        return
    }

    if ($t -match '^(struct|class|union|concept)\b') {
        $kind = $Matches[1]
        $rest = $t.Substring($kind.Length).TrimStart()
        # Skip attributes and alignas(...) before the declared name.
        while ($true) {
            if ($rest -match '^alignas\s*\(') {
                $d = 0; $j = 0
                for (; $j -lt $rest.Length; ++$j) {
                    if ($rest[$j] -eq '(') { ++$d }
                    elseif ($rest[$j] -eq ')') { --$d; if ($d -eq 0) { ++$j; break } }
                }
                $rest = $rest.Substring($j).TrimStart()
                continue
            }
            if ($rest.StartsWith('[[')) {
                $end = $rest.IndexOf(']]')
                if ($end -lt 0) { return }
                $rest = $rest.Substring($end + 2).TrimStart()
                continue
            }
            break
        }
        if ($rest -match '^([A-Za-z_]\w*)') { Add-Entity $set $nsRoot $Matches[1] }
        return
    }

    # Function or variable.  `decltype(auto)` contains a parenthesis that is
    # not the parameter list; neutralise it before locating the declarator.
    # Operator overloads are attributes of their operand types, not named
    # top-level entities, so declarations whose head contains `operator` are
    # skipped (checked before the first `{`/`;`, never against a function body).
    $probe = $t
    $cut = -1
    for ($j = 0; $j -lt $probe.Length; ++$j) {
        if ($probe[$j] -eq ';' -or $probe[$j] -eq '{') { $cut = $j; break }
    }
    if ($cut -ge 0) { $probe = $probe.Substring(0, $cut) }
    if ($probe -match '\boperator\b') { return }
    $scan = $t -replace 'decltype\s*\([^)]*\)', 'decltype'
    $angle = 0; $paren = 0; $firstParen = -1; $stop = -1; $stopChar = ''
    for ($j = 0; $j -lt $scan.Length; ++$j) {
        $c = $scan[$j]
        if ($c -eq '<') { ++$angle }
        elseif ($c -eq '>') { if ($angle -gt 0) { --$angle } }
        elseif ($angle -eq 0 -and $c -eq '(') { $firstParen = $j; break }
        elseif ($angle -eq 0 -and ($c -eq '=' -or $c -eq '{' -or $c -eq ';')) { $stop = $j; $stopChar = $c; break }
    }
    if ($firstParen -ge 0) {
        $head = $scan.Substring(0, $firstParen).TrimEnd()
        $name = Get-LastIdentifier $head
        if ([string]::IsNullOrWhiteSpace($name)) { return }
        if ($name -in @('decltype', 'noexcept', 'sizeof', 'alignof', 'requires', 'operator')) { return }
        Add-Entity $set $nsRoot $name
        return
    }
    if ($stop -ge 0 -and $stopChar -ne ';') {
        $head = $scan.Substring(0, $stop).TrimEnd()
        $name = Get-LastIdentifier $head
        Add-Entity $set $nsRoot $name
    }
    elseif ($stop -ge 0 -and $stopChar -eq ';') {
        $head = $scan.Substring(0, $stop).TrimEnd()
        $name = Get-LastIdentifier $head
        Add-Entity $set $nsRoot $name
    }
    return
}

function Get-ExportedEntities([string]$text) {
$entities = [System.Collections.Generic.HashSet[string]]::new([System.StringComparer]::Ordinal)
$clean = ConvertTo-CleanText $text

# Scope stack: -1 for class/function/block braces; >= 0 for a namespace brace,
# storing how many path components that namespace added to $nsPath.
$scopes = [System.Collections.Generic.Stack[int]]::new()
$nsPath = [System.Collections.Generic.List[string]]::new()
$nsCount = 0
$pendingNamespace = $false
$pendingNsName = ''
$i = 0
while ($i -lt $clean.Length) {
    $c = $clean[$i]
    if ([char]::IsWhiteSpace($c)) { ++$i; continue }

    if ($c -eq '{') {
        if ($pendingNamespace) {
            $parts = @()
            if (-not [string]::IsNullOrWhiteSpace($pendingNsName)) {
                $parts = $pendingNsName.Split('::') | ForEach-Object { $_.Trim() } | Where-Object { $_ -ne '' }
            }
            foreach ($part in $parts) { $nsPath.Add($part) }
            $scopes.Push($parts.Count)
            ++$nsCount
        }
        else { $scopes.Push(-1) }
        $pendingNamespace = $false
        $pendingNsName = ''
        ++$i; continue
    }
    if ($c -eq '}') {
        if ($scopes.Count -gt 0) {
            $partsAdded = $scopes.Pop()
            if ($partsAdded -ge 0) {
                --$nsCount
                for ($p = 0; $p -lt $partsAdded -and $nsPath.Count -gt 0; ++$p) {
                    $nsPath.RemoveAt($nsPath.Count - 1)
                }
            }
        }
        $pendingNamespace = $false
        $pendingNsName = ''
        ++$i; continue
    }
    if ($c -eq ';') {
        $pendingNamespace = $false
        $pendingNsName = ''
        ++$i; continue
    }

    # Detect the `namespace` keyword so ordinary (non-exported) namespace
    # bodies are tracked as well.
    if ([char]::IsLetter($c) -or $c -eq '_') {
        $word = Get-Word $clean $i
        if ($word -eq 'namespace') {
            $j = Skip-Space $clean ($i + $word.Length)
            $nameStart = $j
            while ($j -lt $clean.Length -and ($clean[$j] -eq ':' -or [char]::IsLetterOrDigit($clean[$j]) -or $clean[$j] -eq '_')) { ++$j }
            $name = $clean.Substring($nameStart, $j - $nameStart)
            $k = Skip-Space $clean $j
            if ($k -lt $clean.Length -and $clean[$k] -eq '=') {
                # namespace alias, no scope body
                $i = $k + 1
                continue
            }
            $pendingNamespace = $true
            $pendingNsName = $name
            $i = $j
            continue
        }
        if ($word -eq 'export' -and $scopes.Count -eq $nsCount) {
            $nsRoot = if ($nsPath.Count -gt 0) { $nsPath[0] } else { '' }
            Get-ExportedEntity $clean.Substring($i + 6) $nsRoot $entities
            $i += 6
            continue
        }
        $i += $word.Length
        continue
    }

    ++$i
}

return $entities
}

$entities = [System.Collections.Generic.HashSet[string]]::new([System.StringComparer]::Ordinal)
foreach ($file in $files) {
    $fileEntities = Get-ExportedEntities ([System.IO.File]::ReadAllText($file.FullName))
    foreach ($entity in $fileEntities) { [void]$entities.Add($entity) }
}

$entities | Sort-Object