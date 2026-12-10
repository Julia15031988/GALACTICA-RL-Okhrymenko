# PreToolUse guard for the test-writer subagent (GALACTICA-RL).
#
# Contract
#   exit 0, no output : no objection (other agent, or the call looks allowed).
#                       The normal permission system still decides.
#   exit 0, JSON ask  : the written content needs user review (heuristic).
#   exit 2, stderr    : blocked; stderr is the reason shown to Claude.
#
# This script NEVER returns permissionDecision "allow".
#
# Fail-closed on two levels:
#   1. Inside the script: malformed input, unknown tools, unexpected shapes
#      and every exception end in exit 2.
#   2. Around the script: register it with "onFailure": "block". Documented
#      (Claude Code >= 2.1.295): without it a missing script, a crash or a
#      timeout of a PreToolUse hook does NOT block the tool call.
#
# Tool coverage: this guard allows only Edit, Write and Bash for test-writer
# and blocks every other tool that reaches it (PowerShell, NotebookEdit,
# MultiEdit, ...). The matcher must therefore list those tools, and the
# agent's own "tools"/"disallowedTools" must exclude them as a second layer.
# Read, Grep and Glob are not routed through this guard.
#
# Content review: regular expressions over the text being written. This is a
# HEURISTIC to prompt a human, not a security boundary. It is bypassed by
# string concatenation, getattr, aliases and encoding. It cannot tell
# Path.replace from str.replace, and it asks for every write to tmp_path.
#
# Limits, stated plainly:
#   - Any Python that pytest imports runs with the user's privileges.
#   - Hard links are detected through LinkType at check time only. A link
#     created later (for example by test code) is not covered.
#   - An Edit with an empty new_string deletes text; this script cannot judge
#     whether an assertion was removed. Review the diff.
#
# Portable: no absolute paths. The project root comes from CLAUDE_PROJECT_DIR.
# Pure ASCII on purpose: Windows PowerShell 5.1 reads BOM-less files as ANSI.

param(
    [string]$AgentName = 'test-writer'
)

Set-StrictMode -Version 2.0
$ErrorActionPreference = 'Stop'

# ---- policy ----------------------------------------------------------------
$ProtectedNames = @('conftest.py', 'test_v40_control_characterization.py')
$TestFilePattern = '^test_[a-z0-9_]+\.py\z'
$EnvPrefix = 'PYTHONDONTWRITEBYTECODE=1'
$Interpreter = '.venv/Scripts/python.exe'
$PytestHead = '-m pytest -p no:cacheprovider -m "not checkpoint"'
$RuffHead = '-m ruff check --no-cache'
$TargetPattern = '^tests(/test_[a-z0-9_]+\.py(::[A-Za-z0-9_]+)?)?\z'
$AllowedHint = 'Allowed: PYTHONDONTWRITEBYTECODE=1 .venv/Scripts/python.exe -m pytest -p no:cacheprovider -m "not checkpoint" [-x -q -v -vv -s --no-header --tb=short|line|no|long] [-k word] <tests | tests/test_name.py[::test_name]>...  or  PYTHONDONTWRITEBYTECODE=1 .venv/Scripts/python.exe -m ruff check --no-cache <tests | tests/test_name.py>...'
$ReviewPatterns = @(
    @{ Label = 'subprocess, shell or process spawning'
       Regex = '\b(subprocess|pexpect|pty|multiprocessing|runpy)\b|\bos\.(system|popen|spawn\w*|exec\w*|fork\w*|startfile)\b' },
    @{ Label = 'file system change (os, shutil, pathlib)'
       Regex = '\bos\.(remove|removedirs|unlink|rmdir|rename|renames|replace|chmod|chown|utime|truncate|mkdir|makedirs|link|symlink|open|fdopen)\b|\bshutil\.\w+|\.(unlink|rmdir|rename|touch|mkdir|chmod|symlink_to|hardlink_to|write_text|write_bytes)\(' },
    @{ Label = 'file opened for writing'
       Regex = '\bopen\s*\(\s*(?:[^)]*[,=]\s*)?[''"][rbtU]*[wax+][rbtU+]*[''"]' },
    @{ Label = 'saving data or models, model loading, training'
       Regex = '\.(save|savez|savez_compressed|savetxt|savefig|tofile|dump|to_csv|to_json|to_parquet|to_pickle|to_excel|to_hdf|to_feather|learn)\(|\b(torch|joblib|pickle|cloudpickle|dill|shelve|marshal)\.(save|dump|load)\b|\b(PPO|A2C|SAC|DQN|TD3|DDPG)\.load\b' },
    @{ Label = 'dynamic code or native calls'
       Regex = '(?<![.\w])(eval|exec|compile)\s*\(|__import__|\bimportlib\b|\bctypes\b|\bcffi\b|\bbuiltins\b|__builtins__' },
    @{ Label = 'network access'
       Regex = '\b(socket|urllib|requests|http\.client|smtplib|ftplib|webbrowser)\b' },
    @{ Label = 'reference to experiments/ (training scripts)'
       Regex = '\bexperiments\b' },
    @{ Label = 'literal path to a protected project area'
       Regex = '[''"](?:[^''"]*[/\\])?(models|results|experiments|src|docs|\.claude|\.git|\.venv)(?:[/\\][^''"]*)?[''"]' }
)

# ---- helpers ---------------------------------------------------------------
function Block([string]$reason) {
    [Console]::Error.WriteLine("test-writer-guard: blocked - $reason")
    exit 2
}

function Get-Prop($object, [string]$name) {
    if ($null -eq $object) { return $null }
    $property = $object.PSObject.Properties[$name]
    if ($null -eq $property) { return $null }
    return $property.Value
}

function Read-Payload {
    $encoding = New-Object System.Text.UTF8Encoding($false)
    $reader = New-Object System.IO.StreamReader([Console]::OpenStandardInput(), $encoding)
    try { $text = $reader.ReadToEnd() } finally { $reader.Dispose() }
    if ([string]::IsNullOrWhiteSpace($text)) { Block 'empty hook input' }
    $payload = $text | ConvertFrom-Json
    if ($payload -isnot [System.Management.Automation.PSCustomObject]) {
        Block 'hook input is not a JSON object'
    }
    return $payload
}

# True for symlinks, junctions and other reparse points, and for hard links
# (Windows PowerShell reports them through LinkType).
function Test-LinkedItem($item) {
    if ([int]($item.Attributes -band [System.IO.FileAttributes]::ReparsePoint) -ne 0) {
        return $true
    }
    $linkType = Get-Prop $item 'LinkType'
    return (-not [string]::IsNullOrEmpty([string]$linkType))
}

function Request-Review([string]$reason) {
    $body = @{
        hookSpecificOutput = @{
            hookEventName            = 'PreToolUse'
            permissionDecision       = 'ask'
            permissionDecisionReason = $reason
        }
    }
    [Console]::Out.Write(($body | ConvertTo-Json -Compress -Depth 5))
    exit 0
}

function Get-AllowedTestFile($rawPath, [string]$testsDir) {
    if ($rawPath -isnot [string] -or $rawPath.Length -eq 0) {
        Block 'file_path is missing or not a string'
    }
    if ($rawPath.Length -gt 300) { Block 'file_path is too long' }
    if ($rawPath -match '[\x00-\x1f<>"|?*]') { Block 'file_path has forbidden characters' }
    if ($rawPath -notmatch '^[A-Za-z]:[\\/]') { Block 'file_path must be an absolute drive path' }
    if ($rawPath.IndexOf(':', 2) -ge 0) { Block 'file_path has a stream or extra colon' }

    $segments = $rawPath.Substring(3) -split '[\\/]'
    foreach ($segment in $segments) {
        if ($segment.Length -eq 0 -or $segment -eq '.' -or $segment -eq '..') {
            Block 'file_path has empty, "." or ".." segments'
        }
        if ($segment -match '[. ]\z') { Block 'file_path segment ends with a dot or space' }
        if ($segment -match '^(CON|PRN|AUX|NUL|COM\d|LPT\d)(\..*)?\z') {
            Block 'file_path uses a reserved device name'
        }
    }
    if ($segments[$segments.Count - 1] -match '~\d') {
        Block 'file_path looks like an 8.3 short name'
    }

    $full = [System.IO.Path]::GetFullPath($rawPath)
    $prefix = $testsDir + '\'
    if (-not $full.StartsWith($prefix, [System.StringComparison]::OrdinalIgnoreCase)) {
        Block "only files under tests/ may be written: $rawPath"
    }

    $relative = $full.Substring($prefix.Length)
    if ($relative.Contains('\')) {
        Block 'only files directly inside tests/ may be written (no subdirectories)'
    }
    if ($ProtectedNames -contains $relative.ToLowerInvariant()) {
        Block "protected file, needs the user's separate permission: tests/$relative"
    }
    if ($relative -cnotmatch $TestFilePattern) {
        Block 'only tests/test_<name>.py (lowercase letters, digits, underscore) may be written'
    }

    $testsItem = Get-Item -LiteralPath $testsDir -Force
    if (Test-LinkedItem $testsItem) { Block 'tests/ is a symlink or junction' }

    # Get-Item also returns a dangling link, which Test-Path would call missing.
    $item = Get-Item -LiteralPath $full -Force -ErrorAction SilentlyContinue
    if ($null -ne $item) {
        if ($item.PSIsContainer) { Block 'target is a directory' }
        if (Test-LinkedItem $item) { Block 'target is a symlink, junction or hard link' }
    }
    return $full
}

function Get-ReviewReason([string]$text) {
    foreach ($rule in $ReviewPatterns) {
        if ($text -match $rule.Regex) { return $rule.Label }
    }
    return $null
}

function Get-BashProblem([string]$command) {
    if ($command.Length -gt 400) { return 'command is too long' }
    if ($command -notmatch '^[A-Za-z0-9_:=./" -]+\z') {
        return 'characters outside the allowlist (operators, redirects, substitutions, backslashes and extra quotes are not allowed)'
    }
    $ordinal = [System.StringComparison]::Ordinal

    $rest = $command
    $prefix = $EnvPrefix + ' '
    if (-not $rest.StartsWith($prefix, $ordinal)) { return "command must start with $EnvPrefix" }
    $rest = $rest.Substring($prefix.Length)

    $interpreter = $Interpreter + ' '
    if (-not $rest.StartsWith($interpreter, $ordinal)) { return "interpreter must be $Interpreter" }
    $rest = $rest.Substring($interpreter.Length)
    if ($rest.Contains('  ') -or $rest.EndsWith(' ')) { return 'irregular spacing' }

    if ($rest -ceq $PytestHead -or $rest.StartsWith($PytestHead + ' ', $ordinal)) {
        $kind = 'pytest'
        $tail = $rest.Substring($PytestHead.Length).Trim()
    } elseif ($rest -ceq $RuffHead -or $rest.StartsWith($RuffHead + ' ', $ordinal)) {
        $kind = 'ruff'
        $tail = $rest.Substring($RuffHead.Length).Trim()
    } else {
        return 'only the fixed pytest and ruff commands are allowed'
    }

    $tokens = @()
    if ($tail.Length -gt 0) { $tokens = $tail.Split(' ') }
    $targets = 0
    for ($i = 0; $i -lt $tokens.Count; $i++) {
        $token = $tokens[$i]
        if ($token -cmatch $TargetPattern) {
            if ($kind -eq 'ruff' -and $token.Contains('::')) { return 'ruff takes files, not test ids' }
            $targets++
            continue
        }
        if ($kind -eq 'pytest') {
            if ($token -cmatch '^(-q|-x|-v|-vv|-s|--no-header|--tb=(short|line|no|long))\z') { continue }
            if ($token -ceq '-k') {
                $i++
                if ($i -ge $tokens.Count -or $tokens[$i] -cnotmatch '^[A-Za-z0-9_]+\z') {
                    return '-k takes exactly one plain word'
                }
                continue
            }
        }
        return "argument is not allowed: $token"
    }
    if ($targets -eq 0) { return 'at least one target (tests or tests/test_<name>.py) is required' }
    return $null
}

# ---- main ------------------------------------------------------------------
function Invoke-Guard {
    $payload = Read-Payload

    if ((Get-Prop $payload 'hook_event_name') -cne 'PreToolUse') {
        Block 'unexpected hook event (expected PreToolUse)'
    }

    $agentId = Get-Prop $payload 'agent_id'
    $agentType = Get-Prop $payload 'agent_type'
    if (-not $agentId -and -not $agentType) { exit 0 }      # main session
    if ($agentType -isnot [string] -or $agentType.Length -eq 0) {
        Block 'subagent identity is ambiguous (agent_type is missing)'
    }
    $namePattern = '^([A-Za-z0-9._-]+:)?' + [regex]::Escape($AgentName) + '\z'
    if ($agentType -cnotmatch $namePattern) { exit 0 }      # another agent

    $tool = Get-Prop $payload 'tool_name'
    $toolInput = Get-Prop $payload 'tool_input'
    if ($tool -isnot [string] -or $null -eq $toolInput) { Block 'malformed hook input' }

    $rootRaw = $env:CLAUDE_PROJECT_DIR
    if ([string]::IsNullOrWhiteSpace($rootRaw)) { Block 'CLAUDE_PROJECT_DIR is not set' }
    if ($rootRaw -notmatch '^[A-Za-z]:[\\/]') { Block 'CLAUDE_PROJECT_DIR is not an absolute drive path' }
    $root = [System.IO.Path]::GetFullPath($rootRaw).TrimEnd('\', '/')
    $testsDir = $root + '\tests'
    if (-not (Test-Path -LiteralPath $testsDir -PathType Container)) {
        Block 'tests directory not found'
    }

    switch -CaseSensitive ($tool) {
        'Edit' {
            $null = Get-AllowedTestFile (Get-Prop $toolInput 'file_path') $testsDir
            $text = Get-Prop $toolInput 'new_string'
            if ($text -isnot [string]) { Block 'new_string is missing' }
            $reason = Get-ReviewReason $text
            if ($reason) { Request-Review "test-writer-guard: content needs user review ($reason)" }
        }
        'Write' {
            $null = Get-AllowedTestFile (Get-Prop $toolInput 'file_path') $testsDir
            $text = Get-Prop $toolInput 'content'
            if ($text -isnot [string]) { Block 'content is missing' }
            $reason = Get-ReviewReason $text
            if ($reason) { Request-Review "test-writer-guard: content needs user review ($reason)" }
        }
        'Bash' {
            $command = Get-Prop $toolInput 'command'
            if ($command -isnot [string]) { Block 'command is missing' }
            $cwd = Get-Prop $payload 'cwd'
            if ($cwd -isnot [string] -or
                [System.IO.Path]::GetFullPath($cwd).TrimEnd('\', '/') -ne $root) {
                Block 'commands must run from the project root'
            }
            $problem = Get-BashProblem $command
            if ($problem) { Block "$problem. $AllowedHint" }
        }
        default { Block "tool '$tool' is not allowed for $AgentName" }
    }
}

try {
    Invoke-Guard
} catch {
    [Console]::Error.WriteLine("test-writer-guard: internal error, blocked - $($_.Exception.Message)")
    exit 2
}
exit 0
