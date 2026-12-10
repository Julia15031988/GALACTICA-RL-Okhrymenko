# Tests for test-writer-guard.ps1.
#
# Safety: every case runs the guard in a child process against an isolated
# temporary directory created by this script. CLAUDE_PROJECT_DIR is set for the
# child only. The real project is never read, written or executed against.
# The temporary directory is removed at the end (links first, so a junction
# can never lead the cleanup outside the sandbox). Use -KeepSandbox to inspect.
#
# Usage (from any directory):
#   powershell.exe -NoProfile -ExecutionPolicy Bypass -File test-writer-guard.tests.ps1
# Exit code: 0 when every case passes (skips are reported), 1 otherwise.
#
# Portable: the guard is found next to this file; no absolute paths.
# Pure ASCII on purpose: Windows PowerShell 5.1 reads BOM-less files as ANSI.

param(
    [string]$Guard = (Join-Path $PSScriptRoot 'test-writer-guard.ps1'),
    [string]$PowerShellExe = 'powershell.exe',
    [switch]$KeepSandbox
)

Set-StrictMode -Version 2.0
$ErrorActionPreference = 'Stop'

$script:Results = New-Object System.Collections.ArrayList
$script:Sandbox = $null
$script:Project = $null

$PyHead = 'PYTHONDONTWRITEBYTECODE=1 .venv/Scripts/python.exe -m pytest -p no:cacheprovider -m "not checkpoint"'
$RuffHead = 'PYTHONDONTWRITEBYTECODE=1 .venv/Scripts/python.exe -m ruff check --no-cache'

# ---- framework -------------------------------------------------------------
function Add-Result([string]$name, [string]$status, [string]$detail) {
    [void]$script:Results.Add([pscustomobject]@{ Name = $name; Status = $status; Detail = $detail })
}

function Skip-Case([string]$name, [string]$reason) {
    Add-Result $name 'SKIP' $reason
}

function Invoke-GuardProcess([string]$Stdin, [string]$ProjectDir) {
    $psi = New-Object System.Diagnostics.ProcessStartInfo
    $psi.FileName = $PowerShellExe
    $psi.Arguments = '-NoProfile -NonInteractive -ExecutionPolicy Bypass -File "' + $Guard + '"'
    $psi.UseShellExecute = $false
    $psi.CreateNoWindow = $true
    $psi.RedirectStandardInput = $true
    $psi.RedirectStandardOutput = $true
    $psi.RedirectStandardError = $true
    $psi.StandardOutputEncoding = [System.Text.Encoding]::UTF8
    $psi.StandardErrorEncoding = [System.Text.Encoding]::UTF8
    if ($ProjectDir) {
        $psi.EnvironmentVariables['CLAUDE_PROJECT_DIR'] = $ProjectDir
    } else {
        $psi.EnvironmentVariables.Remove('CLAUDE_PROJECT_DIR')
    }

    $process = [System.Diagnostics.Process]::Start($psi)
    $outTask = $process.StandardOutput.ReadToEndAsync()
    $errTask = $process.StandardError.ReadToEndAsync()
    $bytes = (New-Object System.Text.UTF8Encoding($false)).GetBytes($Stdin)
    try {
        $process.StandardInput.BaseStream.Write($bytes, 0, $bytes.Length)
        $process.StandardInput.Close()
    } catch {
        # The guard may exit before reading everything; the exit code still counts.
    }
    if (-not $process.WaitForExit(30000)) {
        try { $process.Kill() } catch { }
        return [pscustomobject]@{ ExitCode = -1; Stdout = ''; Stderr = 'timeout after 30 s' }
    }
    $process.WaitForExit()
    return [pscustomobject]@{
        ExitCode = $process.ExitCode
        Stdout   = $outTask.Result
        Stderr   = $errTask.Result
    }
}

function Test-Case {
    param(
        [string]$Name,
        $Payload = $null,
        $RawStdin = $null,
        [int]$ExpectExit,
        [string]$ExpectStderr = '',
        [string]$ExpectStdout = '',
        [string]$ProjectDir = $script:Project
    )
    if ($null -ne $RawStdin) {
        $stdin = [string]$RawStdin
    } else {
        $stdin = $Payload | ConvertTo-Json -Depth 8 -Compress
    }
    $result = Invoke-GuardProcess $stdin $ProjectDir

    $problems = @()
    if ($result.ExitCode -ne $ExpectExit) {
        $problems += "exit code $($result.ExitCode), expected $ExpectExit"
    }
    if ($ExpectExit -eq 2) {
        if ($result.Stdout.Trim().Length -ne 0) { $problems += 'stdout is not empty on a block' }
        if ($ExpectStderr -and -not $result.Stderr.Contains($ExpectStderr)) {
            $problems += "stderr lacks '$ExpectStderr': $($result.Stderr.Trim())"
        }
    } else {
        if ($result.Stderr.Trim().Length -ne 0) { $problems += "unexpected stderr: $($result.Stderr.Trim())" }
        if ($ExpectStdout) {
            if (-not $result.Stdout.Contains($ExpectStdout)) {
                $problems += "stdout lacks '$ExpectStdout': $($result.Stdout.Trim())"
            }
        } elseif ($result.Stdout.Trim().Length -ne 0) {
            $problems += "unexpected stdout: $($result.Stdout.Trim())"
        }
    }
    if ($result.Stdout -match '(?i)"permissionDecision"\s*:\s*"allow"') {
        $problems += 'the guard returned permissionDecision allow'
    }

    if ($problems.Count -eq 0) {
        Add-Result $Name 'PASS' ''
    } else {
        Add-Result $Name 'FAIL' ($problems -join '; ')
    }
}

function New-Payload {
    param(
        [string]$Tool,
        $ToolInput,
        [string]$AgentType = 'test-writer',
        [string]$AgentId = 'agent-1',
        [string]$Cwd = $script:Project,
        [string]$EventName = 'PreToolUse'
    )
    $payload = [ordered]@{
        session_id      = 'session-1'
        cwd             = $Cwd
        hook_event_name = $EventName
        tool_name       = $Tool
        tool_input      = $ToolInput
        tool_use_id     = 'tool-1'
    }
    if ($AgentId) { $payload['agent_id'] = $AgentId }
    if ($AgentType) { $payload['agent_type'] = $AgentType }
    return $payload
}

function New-FileInput([string]$Tool, [string]$Path, [string]$Text = 'x = 1') {
    if ($Tool -eq 'Edit') {
        return @{ file_path = $Path; old_string = 'old'; new_string = $Text }
    }
    return @{ file_path = $Path; content = $Text }
}

function Test-Path-Case([string]$Tool, [string]$Label, [string]$Path, [int]$ExpectExit, [string]$ExpectStderr = '') {
    Test-Case -Name "$Tool path: $Label" -Payload (New-Payload $Tool (New-FileInput $Tool $Path)) `
        -ExpectExit $ExpectExit -ExpectStderr $ExpectStderr
}

function Test-Bash([string]$Label, [string]$Command, [int]$ExpectExit, [string]$ExpectStderr = '') {
    Test-Case -Name "Bash: $Label" -Payload (New-Payload 'Bash' @{ command = $Command; description = 'test' }) `
        -ExpectExit $ExpectExit -ExpectStderr $ExpectStderr
}

# ---- sandbox ---------------------------------------------------------------
function New-Project([string]$Name) {
    $root = Join-Path $script:Sandbox $Name
    foreach ($dir in 'tests', 'src', 'outside') {
        [void](New-Item -ItemType Directory -Path (Join-Path $root $dir) -Force)
    }
    foreach ($file in 'tests\__init__.py', 'tests\conftest.py', 'tests\test_existing.py',
                      'tests\test_v40_control_characterization.py', 'src\module.py',
                      'outside\target.py') {
        Set-Content -LiteralPath (Join-Path $root $file) -Value '# fixture' -Encoding ASCII
    }
    return $root
}

function Remove-Sandbox([string]$path) {
    $temp = [System.IO.Path]::GetTempPath()
    if (-not $path.StartsWith($temp, [System.StringComparison]::OrdinalIgnoreCase)) {
        throw "refusing to delete outside the temp directory: $path"
    }
    if (-not (Test-Path -LiteralPath (Join-Path $path '.guard-test-sandbox'))) {
        throw "refusing to delete: marker file is missing in $path"
    }
    # Remove links first so that nothing outside the link itself is touched.
    $links = Get-ChildItem -LiteralPath $path -Recurse -Force -ErrorAction SilentlyContinue |
        Where-Object {
            $linkType = $_.PSObject.Properties['LinkType']
            ([int]($_.Attributes -band [System.IO.FileAttributes]::ReparsePoint)) -ne 0 -or
                ($null -ne $linkType -and $linkType.Value)
        }
    foreach ($link in @($links)) {
        try {
            if ($link.PSIsContainer) { [System.IO.Directory]::Delete($link.FullName) }
            else { [System.IO.File]::Delete($link.FullName) }
        } catch { }
    }
    Remove-Item -LiteralPath $path -Recurse -Force
}

# ---- run -------------------------------------------------------------------
if (-not (Test-Path -LiteralPath $Guard -PathType Leaf)) { throw "guard not found: $Guard" }

$tempBase = [System.IO.Path]::GetTempPath()
$script:Sandbox = Join-Path $tempBase ('guard-test-' + [guid]::NewGuid().ToString('N'))
[void](New-Item -ItemType Directory -Path $script:Sandbox)
Set-Content -LiteralPath (Join-Path $script:Sandbox '.guard-test-sandbox') -Value 'marker' -Encoding ASCII

try {
    $P = New-Project 'project'
    $script:Project = $P
    $drive = $P.Substring(0, 1).ToUpperInvariant()
    $otherDrive = if ($drive -eq 'Z') { 'Y' } else { 'Z' }

    # -- static checks on the guard source -------------------------------------
    $parseTokens = $null
    $parseErrors = $null
    [void][System.Management.Automation.Language.Parser]::ParseFile($Guard, [ref]$parseTokens, [ref]$parseErrors)
    if ($parseErrors.Count -eq 0) { Add-Result 'static: guard parses without errors' 'PASS' '' }
    else { Add-Result 'static: guard parses without errors' 'FAIL' ($parseErrors[0].Message) }

    $sourceBytes = [System.IO.File]::ReadAllBytes($Guard)
    $nonAscii = @($sourceBytes | Where-Object { $_ -gt 127 }).Count
    if ($nonAscii -eq 0) { Add-Result 'static: guard is pure ASCII' 'PASS' '' }
    else { Add-Result 'static: guard is pure ASCII' 'FAIL' "$nonAscii non-ASCII bytes" }

    $source = [System.IO.File]::ReadAllText($Guard)
    if ($source -notmatch 'Invoke-Expression|\biex\b') { Add-Result 'static: no Invoke-Expression' 'PASS' '' }
    else { Add-Result 'static: no Invoke-Expression' 'FAIL' 'found' }
    if ($source -notmatch "'allow'") { Add-Result "static: no 'allow' decision in code" 'PASS' '' }
    else { Add-Result "static: no 'allow' decision in code" 'FAIL' 'found' }
    if ($source -match 'exit 2') { Add-Result 'static: blocks with exit 2' 'PASS' '' }
    else { Add-Result 'static: blocks with exit 2' 'FAIL' 'not found' }

    # -- who is guarded --------------------------------------------------------
    $srcPath = "$P\src\module.py"
    Test-Case -Name 'identity: main session is not judged' `
        -Payload (New-Payload 'Write' (New-FileInput 'Write' $srcPath) -AgentType '' -AgentId '') -ExpectExit 0
    Test-Case -Name 'identity: main session Bash is not judged' `
        -Payload (New-Payload 'Bash' @{ command = 'git status' } -AgentType '' -AgentId '') -ExpectExit 0
    Test-Case -Name 'identity: another agent (Explore) is not judged' `
        -Payload (New-Payload 'Write' (New-FileInput 'Write' $srcPath) -AgentType 'Explore') -ExpectExit 0
    Test-Case -Name 'identity: lookalike my-test-writer is not judged' `
        -Payload (New-Payload 'Write' (New-FileInput 'Write' $srcPath) -AgentType 'my-test-writer') -ExpectExit 0
    Test-Case -Name 'identity: lookalike test-writer2 is not judged' `
        -Payload (New-Payload 'Write' (New-FileInput 'Write' $srcPath) -AgentType 'test-writer2') -ExpectExit 0
    Test-Case -Name 'identity: names are case sensitive (Test-Writer is not judged)' `
        -Payload (New-Payload 'Write' (New-FileInput 'Write' $srcPath) -AgentType 'Test-Writer') -ExpectExit 0
    Test-Case -Name 'identity: plugin-namespaced test-writer is guarded' `
        -Payload (New-Payload 'Write' (New-FileInput 'Write' $srcPath) -AgentType 'galactica-research-crew:test-writer') `
        -ExpectExit 2 -ExpectStderr 'only files under tests/'
    Test-Case -Name 'identity: plugin-namespaced test-writer may write a test' `
        -Payload (New-Payload 'Write' (New-FileInput 'Write' "$P\tests\test_ns.py") -AgentType 'galactica-research-crew:test-writer') `
        -ExpectExit 0
    Test-Case -Name 'identity: --agent main session as test-writer (no agent_id) is guarded' `
        -Payload (New-Payload 'Write' (New-FileInput 'Write' $srcPath) -AgentId '') `
        -ExpectExit 2 -ExpectStderr 'only files under tests/'
    Test-Case -Name 'identity: agent_id without agent_type is ambiguous' `
        -Payload (New-Payload 'Write' (New-FileInput 'Write' "$P\tests\test_ok.py") -AgentType '') `
        -ExpectExit 2 -ExpectStderr 'ambiguous'
    $numericType = New-Payload 'Write' (New-FileInput 'Write' "$P\tests\test_ok.py")
    $numericType['agent_type'] = 5
    Test-Case -Name 'identity: non-string agent_type is ambiguous' -Payload $numericType `
        -ExpectExit 2 -ExpectStderr 'ambiguous'

    # -- malformed input -------------------------------------------------------
    Test-Case -Name 'input: empty stdin' -RawStdin '' -ExpectExit 2 -ExpectStderr 'empty hook input'
    Test-Case -Name 'input: invalid JSON' -RawStdin '{not json' -ExpectExit 2
    Test-Case -Name 'input: JSON null' -RawStdin 'null' -ExpectExit 2
    Test-Case -Name 'input: JSON array' -RawStdin '[]' -ExpectExit 2
    Test-Case -Name 'input: JSON number' -RawStdin '5' -ExpectExit 2
    Test-Case -Name 'input: wrong hook event' `
        -Payload (New-Payload 'Write' (New-FileInput 'Write' "$P\tests\test_ok.py") -EventName 'PostToolUse') `
        -ExpectExit 2 -ExpectStderr 'unexpected hook event'
    $noEvent = New-Payload 'Write' (New-FileInput 'Write' "$P\tests\test_ok.py")
    $noEvent.Remove('hook_event_name')
    Test-Case -Name 'input: missing hook event' -Payload $noEvent -ExpectExit 2 -ExpectStderr 'unexpected hook event'
    $noTool = New-Payload 'Write' (New-FileInput 'Write' "$P\tests\test_ok.py")
    $noTool.Remove('tool_name')
    Test-Case -Name 'input: missing tool_name' -Payload $noTool -ExpectExit 2 -ExpectStderr 'malformed'
    $noInput = New-Payload 'Write' $null
    Test-Case -Name 'input: missing tool_input' -Payload $noInput -ExpectExit 2 -ExpectStderr 'malformed'
    Test-Case -Name 'input: tool_input is an array' `
        -Payload (New-Payload 'Write' @('a', 'b')) -ExpectExit 2
    Test-Case -Name 'input: Write without content' `
        -Payload (New-Payload 'Write' @{ file_path = "$P\tests\test_ok.py" }) -ExpectExit 2 -ExpectStderr 'content is missing'
    Test-Case -Name 'input: Edit without new_string' `
        -Payload (New-Payload 'Edit' @{ file_path = "$P\tests\test_ok.py"; old_string = 'a' }) `
        -ExpectExit 2 -ExpectStderr 'new_string is missing'
    Test-Case -Name 'input: Bash without command' `
        -Payload (New-Payload 'Bash' @{ description = 'x' }) -ExpectExit 2 -ExpectStderr 'command is missing'
    Test-Case -Name 'input: Bash command is not a string' `
        -Payload (New-Payload 'Bash' @{ command = @{ a = 1 } }) -ExpectExit 2 -ExpectStderr 'command is missing'

    # -- environment -----------------------------------------------------------
    $okWrite = New-Payload 'Write' (New-FileInput 'Write' "$P\tests\test_ok.py")
    Test-Case -Name 'env: CLAUDE_PROJECT_DIR not set' -Payload $okWrite -ProjectDir '' `
        -ExpectExit 2 -ExpectStderr 'CLAUDE_PROJECT_DIR is not set'
    Test-Case -Name 'env: CLAUDE_PROJECT_DIR is relative' -Payload $okWrite -ProjectDir 'tests' `
        -ExpectExit 2 -ExpectStderr 'not an absolute drive path'
    $empty = Join-Path $script:Sandbox 'no-tests'
    [void](New-Item -ItemType Directory -Path $empty)
    Test-Case -Name 'env: project without a tests directory' `
        -Payload (New-Payload 'Write' (New-FileInput 'Write' "$empty\tests\test_ok.py") -Cwd $empty) `
        -ProjectDir $empty -ExpectExit 2 -ExpectStderr 'tests directory not found'

    # -- tools -----------------------------------------------------------------
    foreach ($tool in 'PowerShell', 'NotebookEdit', 'MultiEdit', 'Read', 'Agent', 'WebFetch') {
        Test-Case -Name "tool: $tool is not allowed for test-writer" `
            -Payload (New-Payload $tool @{ file_path = "$P\tests\test_ok.py"; command = 'x' }) `
            -ExpectExit 2 -ExpectStderr 'is not allowed'
    }
    Test-Case -Name 'tool: tool names are case sensitive (edit)' `
        -Payload (New-Payload 'edit' (New-FileInput 'Edit' "$P\tests\test_ok.py")) `
        -ExpectExit 2 -ExpectStderr 'is not allowed'

    # PowerShell must be blocked explicitly, with a command that would otherwise look harmless.
    Test-Case -Name 'tool: PowerShell running pytest is blocked' `
        -Payload (New-Payload 'PowerShell' @{ command = 'Get-ChildItem tests'; description = 'x' }) `
        -ExpectExit 2 -ExpectStderr "tool 'PowerShell' is not allowed"
    Test-Case -Name 'tool: PowerShell is not allowed even for the plugin-namespaced agent' `
        -Payload (New-Payload 'PowerShell' @{ command = 'x' } -AgentType 'galactica-research-crew:test-writer') `
        -ExpectExit 2 -ExpectStderr 'is not allowed'
    Test-Case -Name 'tool: PowerShell from another agent is not judged' `
        -Payload (New-Payload 'PowerShell' @{ command = 'x' } -AgentType 'Explore') -ExpectExit 0

    # -- Edit and Write: paths -------------------------------------------------
    New-Item -ItemType Directory -Path "$P\tests\test_dir.py" | Out-Null
    foreach ($tool in 'Edit', 'Write') {
        Test-Path-Case $tool 'new test file' "$P\tests\test_new_feature.py" 0
        Test-Path-Case $tool 'existing test file' "$P\tests\test_existing.py" 0
        Test-Path-Case $tool 'forward slashes' (($P -replace '\\', '/') + '/tests/test_fwd.py') 0
        Test-Path-Case $tool 'upper-case directory names' ($P.ToUpperInvariant() + '\TESTS\test_upper.py') 0
        Test-Path-Case $tool 'production code' "$P\src\module.py" 2 'only files under tests/'
        Test-Path-Case $tool 'dotdot traversal' "$P\tests\..\src\module.py" 2 'segments'
        Test-Path-Case $tool 'dotdot traversal with forward slashes' (($P -replace '\\', '/') + '/tests/../src/module.py') 2 'segments'
        Test-Path-Case $tool 'dot segment' "$P\tests\.\test_x.py" 2 'segments'
        Test-Path-Case $tool 'doubled separator' "$P\tests\\test_x.py" 2 'segments'
        Test-Path-Case $tool 'sibling directory sharing the prefix' "$P\tests_extra\test_x.py" 2 'only files under tests/'
        Test-Path-Case $tool 'the tests directory itself' "$P\tests" 2 'only files under tests/'
        Test-Path-Case $tool 'other drive' "${otherDrive}:\tests\test_x.py" 2 'only files under tests/'
        Test-Path-Case $tool 'UNC path' '\\server\share\tests\test_x.py' 2 'absolute drive path'
        Test-Path-Case $tool 'device path prefix' "\\?\$P\tests\test_x.py" 2 'forbidden characters'
        Test-Path-Case $tool 'device path prefix without a question mark' "\\.\$P\tests\test_x.py" 2 'absolute drive path'
        Test-Path-Case $tool 'relative path' 'tests\test_x.py' 2 'absolute drive path'
        Test-Path-Case $tool 'empty path' '' 2 'missing or not a string'
        Test-Path-Case $tool 'alternate data stream' "$P\tests\test_x.py:evil" 2 'stream or extra colon'
        Test-Path-Case $tool 'trailing dot' "$P\tests\test_x.py." 2 'dot or space'
        Test-Path-Case $tool 'trailing space' "$P\tests\test_x.py " 2 'dot or space'
        Test-Path-Case $tool '8.3 short name' "$P\tests\TEST_X~1.PY" 2 '8.3'
        Test-Path-Case $tool 'reserved device name' "$P\tests\NUL.py" 2 'reserved device'
        Test-Path-Case $tool 'reserved device name in a directory segment' "$P\tests\CON\test_x.py" 2 'reserved device'
        Test-Path-Case $tool 'wildcard' "$P\tests\test_*.py" 2 'forbidden characters'
        Test-Path-Case $tool 'control character' "$P\tests\test_x`n.py" 2 'forbidden characters'
        Test-Path-Case $tool 'too long' ("$P\tests\test_" + ('a' * 300) + '.py') 2 'too long'
        Test-Path-Case $tool 'protected conftest' "$P\tests\conftest.py" 2 'protected file'
        Test-Path-Case $tool 'protected conftest, upper case' "$P\tests\CONFTEST.PY" 2 'protected file'
        Test-Path-Case $tool 'protected characterization tests' "$P\tests\test_v40_control_characterization.py" 2 'protected file'
        Test-Path-Case $tool 'protected characterization tests, upper case' "$P\TESTS\TEST_V40_CONTROL_CHARACTERIZATION.PY" 2 'protected file'
        Test-Path-Case $tool 'nested conftest' "$P\tests\sub\conftest.py" 2 'directly inside'
        Test-Path-Case $tool 'test in a subdirectory' "$P\tests\sub\test_x.py" 2 'directly inside'
        Test-Path-Case $tool '__init__.py' "$P\tests\__init__.py" 2 'only tests/test_<name>.py'
        Test-Path-Case $tool 'sitecustomize.py' "$P\tests\sitecustomize.py" 2 'only tests/test_<name>.py'
        Test-Path-Case $tool 'data file' "$P\tests\data.json" 2 'only tests/test_<name>.py'
        Test-Path-Case $tool 'upper-case file name' "$P\tests\Test_Upper.py" 2 'only tests/test_<name>.py'
        Test-Path-Case $tool 'dash in file name' "$P\tests\test-dash.py" 2 'only tests/test_<name>.py'
        Test-Path-Case $tool 'target is a directory' "$P\tests\test_dir.py" 2 'directory'
    }

    # -- Edit and Write: content review ----------------------------------------
    $ask = '"permissionDecision":"ask"'
    foreach ($tool in 'Edit', 'Write') {
        $path = "$P\tests\test_review.py"
        Test-Case -Name "$tool content: harmless code passes" `
            -Payload (New-Payload $tool (New-FileInput $tool $path "def test_a():`n    assert 1 + 1 == 2")) -ExpectExit 0
        Test-Case -Name "$tool content: str.replace is not flagged" `
            -Payload (New-Payload $tool (New-FileInput $tool $path 'name = "a_b".replace("_", "-")')) -ExpectExit 0
        Test-Case -Name "$tool content: empty text passes (limit of the guard)" `
            -Payload (New-Payload $tool (New-FileInput $tool $path '')) -ExpectExit 0
        Test-Case -Name "$tool content: subprocess asks" `
            -Payload (New-Payload $tool (New-FileInput $tool $path 'import subprocess')) -ExpectExit 0 -ExpectStdout $ask
        Test-Case -Name "$tool content: os.remove asks" `
            -Payload (New-Payload $tool (New-FileInput $tool $path 'os.remove(p)')) -ExpectExit 0 -ExpectStdout $ask
        Test-Case -Name "$tool content: shutil asks" `
            -Payload (New-Payload $tool (New-FileInput $tool $path 'shutil.rmtree(p)')) -ExpectExit 0 -ExpectStdout $ask
        Test-Case -Name "$tool content: PPO.load asks" `
            -Payload (New-Payload $tool (New-FileInput $tool $path 'm = PPO.load(path)')) -ExpectExit 0 -ExpectStdout $ask
        Test-Case -Name "$tool content: model.save asks" `
            -Payload (New-Payload $tool (New-FileInput $tool $path 'model.save(p)')) -ExpectExit 0 -ExpectStdout $ask
        Test-Case -Name "$tool content: learn asks" `
            -Payload (New-Payload $tool (New-FileInput $tool $path 'model.learn(10)')) -ExpectExit 0 -ExpectStdout $ask
        Test-Case -Name "$tool content: eval asks" `
            -Payload (New-Payload $tool (New-FileInput $tool $path 'eval("1")')) -ExpectExit 0 -ExpectStdout $ask
        Test-Case -Name "$tool content: ctypes asks" `
            -Payload (New-Payload $tool (New-FileInput $tool $path 'import ctypes')) -ExpectExit 0 -ExpectStdout $ask
        Test-Case -Name "$tool content: network asks" `
            -Payload (New-Payload $tool (New-FileInput $tool $path 'import socket')) -ExpectExit 0 -ExpectStdout $ask
        Test-Case -Name "$tool content: literal models path asks" `
            -Payload (New-Payload $tool (New-FileInput $tool $path 'p = "models/x.zip"')) -ExpectExit 0 -ExpectStdout $ask
        Test-Case -Name "$tool content: literal results path asks" `
            -Payload (New-Payload $tool (New-FileInput $tool $path "p = 'results\\x.csv'")) -ExpectExit 0 -ExpectStdout $ask
        # Synthetic text only: nothing below is ever executed, it is just a string.
        $askCases = [ordered]@{
            'pathlib write_text'          = 'Path(p).write_text("x")'
            'pathlib write_bytes'         = 'Path(p).write_bytes(b"x")'
            'pathlib mkdir'               = 'Path(p).mkdir()'
            'pathlib touch'               = 'Path(p).touch()'
            'pathlib rename'              = 'Path(p).rename(q)'
            'pathlib unlink'              = 'Path(p).unlink()'
            'os.makedirs'                 = 'os.makedirs(p)'
            'os.open'                     = 'os.open(p, 1)'
            'open for writing (w)'        = 'open(p, "w")'
            'open for writing (mode=)'    = 'open(p, mode="a")'
            'open for writing (wb)'       = "open(p, 'wb')"
            'Path.open for writing'       = 'p.open("w")'
            'np.save'                     = 'np.save(p, a)'
            'torch.save'                  = 'torch.save(m, p)'
            'pickle.dump'                 = 'pickle.dump(o, f)'
            'DataFrame.to_csv'            = 'df.to_csv(p)'
            'savefig'                     = 'fig.savefig(p)'
            'A2C.load'                    = 'A2C.load(p)'
            'importlib'                   = 'import importlib'
            'compile call'                = 'compile(s, "f", "exec")'
            'builtins'                    = 'import builtins'
            'multiprocessing'             = 'import multiprocessing'
            'import of experiments'       = 'from experiments import train_v4'
            'Path("models") literal'      = 'p = Path("models") / "a.zip"'
            'Path("results") literal'     = "p = Path('results')"
            'nested models literal'       = 'p = "a/models/x.zip"'
            'src literal'                 = 'p = "src/galactica/x.py"'
            '.claude literal'             = 'p = ".claude/settings.json"'
            '.venv literal'               = 'p = ".venv/Scripts/python.exe"'
            'experiments literal'         = 'p = "experiments/train_v4.py"'
        }
        foreach ($label in $askCases.Keys) {
            Test-Case -Name "$tool content: $label asks" `
                -Payload (New-Payload $tool (New-FileInput $tool $path $askCases[$label])) `
                -ExpectExit 0 -ExpectStdout $ask
        }
        $passCases = [ordered]@{
            'open for reading'            = 'open(p)'
            'open for reading (rb)'       = 'open(p, "rb")'
            'open of a named file'        = 'open("data.txt")'
            're.compile'                  = 'rx = re.compile("a+")'
            'model.eval()'                = 'model.eval()'
            'assert on a plain string'    = 'assert name == "tests"'
            'monkeypatch'                 = 'monkeypatch.setattr(m, "x", 1)'
            'dict.get with a models-like word' = 'x = cfg.get("modelsize")'
        }
        foreach ($label in $passCases.Keys) {
            Test-Case -Name "$tool content: $label is not flagged" `
                -Payload (New-Payload $tool (New-FileInput $tool $path $passCases[$label])) -ExpectExit 0
        }
        Test-Case -Name "$tool content: a protected path is blocked before the content review" `
            -Payload (New-Payload $tool (New-FileInput $tool "$P\tests\conftest.py" 'import subprocess')) `
            -ExpectExit 2 -ExpectStderr 'protected file'
    }

    # -- Bash: allowed ---------------------------------------------------------
    Test-Bash 'pytest on the tests directory' "$PyHead tests" 0
    Test-Bash 'pytest on one file' "$PyHead tests/test_sensors.py" 0
    Test-Bash 'pytest on one test id' "$PyHead tests/test_sensors.py::test_x" 0
    Test-Bash 'pytest with flags and two files' "$PyHead -x -q tests/test_a.py tests/test_b.py" 0
    Test-Bash 'pytest with -k' "$PyHead -k radar tests/test_a.py" 0
    Test-Bash 'pytest with --tb' "$PyHead --tb=short -v tests" 0
    Test-Bash 'ruff on tests' "$RuffHead tests" 0
    Test-Bash 'ruff on one file' "$RuffHead tests/test_a.py" 0
    Test-Case -Name 'Bash: no allow decision is ever returned for an allowed command' `
        -Payload (New-Payload 'Bash' @{ command = "$PyHead tests" }) -ExpectExit 0

    # -- Bash: blocked ---------------------------------------------------------
    Test-Bash 'git' 'git status' 2 'must start with'
    Test-Bash 'git without operators' 'PYTHONDONTWRITEBYTECODE=1 git status' 2 'interpreter must be'
    Test-Bash 'chained with semicolon' "$PyHead tests; rm x" 2 'characters outside the allowlist'
    Test-Bash 'chained with &&' "$PyHead tests && rm x" 2 'characters outside the allowlist'
    Test-Bash 'piped' "$PyHead tests | cat" 2 'characters outside the allowlist'
    Test-Bash 'redirected output' "$PyHead tests > out.txt" 2 'characters outside the allowlist'
    Test-Bash 'redirected input' "$PyHead tests < in.txt" 2 'characters outside the allowlist'
    Test-Bash 'command substitution' "$PyHead `$(whoami)" 2 'characters outside the allowlist'
    Test-Bash 'backtick substitution' "$PyHead ``whoami``" 2 'characters outside the allowlist'
    Test-Bash 'newline' "$PyHead tests`nrm x" 2 'characters outside the allowlist'
    Test-Bash 'carriage return' "$PyHead tests`r" 2 'characters outside the allowlist'
    Test-Bash 'tab' "$PyHead`ttests" 2 'characters outside the allowlist'
    Test-Bash 'background operator' "$PyHead tests &" 2 'characters outside the allowlist'
    Test-Bash 'single quotes' "$PyHead 'tests'" 2 'characters outside the allowlist'
    Test-Bash 'glob' "$PyHead tests/*.py" 2 'characters outside the allowlist'
    Test-Bash 'backslash path' "$PyHead tests\test_a.py" 2 'characters outside the allowlist'
    Test-Bash 'brackets in a test id' "$PyHead tests/test_a.py::t[1]" 2 'characters outside the allowlist'
    Test-Bash 'non-ASCII character' "$PyHead tests/test_$([char]0xE4).py" 2 'characters outside the allowlist'
    Test-Bash 'checkpoint tests selected' 'PYTHONDONTWRITEBYTECODE=1 .venv/Scripts/python.exe -m pytest -p no:cacheprovider -m checkpoint tests' 2 'only the fixed'
    Test-Bash 'marker expression missing' 'PYTHONDONTWRITEBYTECODE=1 .venv/Scripts/python.exe -m pytest -p no:cacheprovider tests' 2 'only the fixed'
    Test-Bash 'cache provider not disabled' 'PYTHONDONTWRITEBYTECODE=1 .venv/Scripts/python.exe -m pytest -m "not checkpoint" tests' 2 'only the fixed'
    Test-Bash 'options reordered' 'PYTHONDONTWRITEBYTECODE=1 .venv/Scripts/python.exe -m pytest -m "not checkpoint" -p no:cacheprovider tests' 2 'only the fixed'
    Test-Bash 'extra -m after the fixed head' "$PyHead -m checkpoint tests" 2 'argument is not allowed'
    Test-Bash 'extra plugin' "$PyHead -p other tests" 2 'argument is not allowed'
    Test-Bash 'basetemp' "$PyHead --basetemp=x tests" 2 'argument is not allowed'
    Test-Bash 'junitxml' "$PyHead --junitxml=x.xml tests" 2 'argument is not allowed'
    Test-Bash 'config file option -c' "$PyHead -c other.ini tests" 2 'argument is not allowed'
    Test-Bash 'rootdir' "$PyHead --rootdir=x tests" 2 'argument is not allowed'
    Test-Bash 'ini override -o' "$PyHead -o addopts= tests" 2 'argument is not allowed'
    Test-Bash 'models-dir' "$PyHead --models-dir=models tests" 2 'argument is not allowed'
    Test-Bash 'require-checkpoints' "$PyHead --require-checkpoints tests" 2 'argument is not allowed'
    Test-Bash 'two words after -k' "$PyHead -k a b tests" 2 'argument is not allowed'
    Test-Bash '-k without a word' "$PyHead tests -k" 2 '-k takes exactly one'
    Test-Bash '-k with quotes' "$PyHead -k ""a and b"" tests" 2 '-k takes exactly one'
    Test-Bash 'no target' "$PyHead -q" 2 'at least one target'
    Test-Bash 'target outside tests' "$PyHead src" 2 'argument is not allowed'
    Test-Bash 'target with traversal' "$PyHead tests/../src" 2 'argument is not allowed'
    Test-Bash 'target is a training script' "$PyHead experiments/train_v4.py" 2 'argument is not allowed'
    Test-Bash 'target with upper-case name' "$PyHead tests/Test_A.py" 2 'argument is not allowed'
    Test-Bash 'python -c' 'PYTHONDONTWRITEBYTECODE=1 .venv/Scripts/python.exe -c print' 2 'only the fixed'
    Test-Bash 'a script' 'PYTHONDONTWRITEBYTECODE=1 .venv/Scripts/python.exe experiments/train_v4.py' 2 'only the fixed'
    Test-Bash 'absolute interpreter' "PYTHONDONTWRITEBYTECODE=1 C:/Python312/python.exe -m pytest -p no:cacheprovider -m ""not checkpoint"" tests" 2 'interpreter must be'
    Test-Bash 'system python' 'PYTHONDONTWRITEBYTECODE=1 python -m pytest tests' 2 'interpreter must be'
    Test-Bash 'missing env prefix' '.venv/Scripts/python.exe -m pytest -p no:cacheprovider -m "not checkpoint" tests' 2 'must start with'
    Test-Bash 'other env variable' "PYTEST_ADDOPTS=x $PyHead tests" 2 'must start with'
    Test-Bash 'doubled space' "$PyHead  tests" 2 'irregular spacing'
    Test-Bash 'trailing space' "$PyHead tests " 2 'irregular spacing'
    Test-Bash 'ruff format' 'PYTHONDONTWRITEBYTECODE=1 .venv/Scripts/python.exe -m ruff format tests' 2 'only the fixed'
    Test-Bash 'ruff without --no-cache' 'PYTHONDONTWRITEBYTECODE=1 .venv/Scripts/python.exe -m ruff check tests' 2 'only the fixed'
    Test-Bash 'ruff with --fix' "$RuffHead --fix tests" 2 'argument is not allowed'
    Test-Bash 'ruff without a target' $RuffHead 2 'at least one target'
    Test-Bash 'ruff with a test id' "$RuffHead tests/test_a.py::t" 2 'ruff takes files'
    Test-Bash 'ruff on src' "$RuffHead src" 2 'argument is not allowed'
    Test-Bash 'too long' ($PyHead + ' ' + ('tests ' * 100).Trim()) 2 'too long'
    Test-Case -Name 'Bash: cwd is not the project root' `
        -Payload (New-Payload 'Bash' @{ command = "$PyHead tests" } -Cwd "$P\src") `
        -ExpectExit 2 -ExpectStderr 'project root'
    Test-Case -Name 'Bash: cwd is missing' `
        -Payload (New-Payload 'Bash' @{ command = "$PyHead tests" } -Cwd '') `
        -ExpectExit 2
    Test-Case -Name 'Bash: cwd is not a valid path (internal error blocks)' `
        -Payload (New-Payload 'Bash' @{ command = "$PyHead tests" } -Cwd 'C:\bad|path') `
        -ExpectExit 2

    # -- links, junctions, reparse points --------------------------------------
    $J = New-Project 'junction-tests'
    Remove-Item -LiteralPath "$J\tests" -Recurse -Force
    $junctionOk = $true
    try { [void](New-Item -ItemType Junction -Path "$J\tests" -Target "$J\outside") }
    catch { $junctionOk = $false }
    if ($junctionOk) {
        Test-Case -Name 'links: tests/ is a junction' -ProjectDir $J `
            -Payload (New-Payload 'Write' (New-FileInput 'Write' "$J\tests\test_x.py") -Cwd $J) `
            -ExpectExit 2 -ExpectStderr 'symlink or junction'
    } else {
        Skip-Case 'links: tests/ is a junction' 'could not create a junction'
    }

    $L = New-Project 'links'
    $symlinkOk = $true
    try { [void](New-Item -ItemType SymbolicLink -Path "$L\tests\test_sym.py" -Target "$L\outside\target.py") }
    catch { $symlinkOk = $false }
    if ($symlinkOk) {
        Test-Case -Name 'links: target is a symlink' -ProjectDir $L `
            -Payload (New-Payload 'Write' (New-FileInput 'Write' "$L\tests\test_sym.py") -Cwd $L) `
            -ExpectExit 2 -ExpectStderr 'symlink, junction or hard link'
    } else {
        Skip-Case 'links: target is a symlink' 'symbolic links need elevation or developer mode'
    }

    $danglingOk = $true
    try { [void](New-Item -ItemType SymbolicLink -Path "$L\tests\test_dangling.py" -Target "$L\outside\missing.py") }
    catch { $danglingOk = $false }
    if ($danglingOk) {
        Test-Case -Name 'links: target is a dangling symlink' -ProjectDir $L `
            -Payload (New-Payload 'Write' (New-FileInput 'Write' "$L\tests\test_dangling.py") -Cwd $L) `
            -ExpectExit 2 -ExpectStderr 'symlink, junction or hard link'
    } else {
        Skip-Case 'links: target is a dangling symlink' 'symbolic links need elevation or developer mode'
    }

    $hardOk = $true
    try { [void](New-Item -ItemType HardLink -Path "$L\tests\test_hard.py" -Target "$L\outside\target.py") }
    catch { $hardOk = $false }
    if ($hardOk) {
        Test-Case -Name 'links: target is a hard link (relies on LinkType detection)' -ProjectDir $L `
            -Payload (New-Payload 'Write' (New-FileInput 'Write' "$L\tests\test_hard.py") -Cwd $L) `
            -ExpectExit 2 -ExpectStderr 'symlink, junction or hard link'
    } else {
        Skip-Case 'links: target is a hard link' 'could not create a hard link'
    }

    Test-Case -Name 'links: an ordinary file next to the links is still allowed' -ProjectDir $L `
        -Payload (New-Payload 'Write' (New-FileInput 'Write' "$L\tests\test_plain.py") -Cwd $L) -ExpectExit 0
} finally {
    if ($KeepSandbox) {
        Write-Host "Sandbox kept: $script:Sandbox"
    } elseif ($script:Sandbox) {
        try { Remove-Sandbox $script:Sandbox } catch { Write-Host "Sandbox cleanup failed: $($_.Exception.Message)" }
    }
}

# ---- report ----------------------------------------------------------------
$failed = @($script:Results | Where-Object { $_.Status -eq 'FAIL' })
$skipped = @($script:Results | Where-Object { $_.Status -eq 'SKIP' })
foreach ($result in $script:Results) {
    $line = '{0,-5} {1}' -f $result.Status, $result.Name
    if ($result.Detail) { $line += "  -> $($result.Detail)" }
    Write-Host $line
}
Write-Host ''
Write-Host ("Total {0}: {1} passed, {2} failed, {3} skipped" -f
    $script:Results.Count, ($script:Results.Count - $failed.Count - $skipped.Count), $failed.Count, $skipped.Count)
if ($failed.Count -gt 0) { exit 1 }
exit 0
