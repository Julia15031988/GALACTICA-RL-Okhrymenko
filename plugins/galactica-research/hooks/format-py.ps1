# PostToolUse hook: run `ruff format` on the single Python file just edited.
# Only files inside the project directory are formatted.
# Exit 0 = nothing to do / success. Exit 2 = failure, stderr is shown to Claude.

function Fail([string]$message) {
    [Console]::Error.WriteLine("format-py hook: $message")
    exit 2
}

try {
    $payload = [Console]::In.ReadToEnd() | ConvertFrom-Json
    $path = $payload.tool_input.file_path
} catch {
    Fail "cannot parse hook input: $_"
}

# Only Python files; anything else is not this hook's business.
if (-not $path -or $path -notlike '*.py') { exit 0 }
if (-not (Test-Path -LiteralPath $path)) { exit 0 }

$root = if ($env:CLAUDE_PROJECT_DIR) { $env:CLAUDE_PROJECT_DIR } else { (Get-Location).Path }
$root = [System.IO.Path]::GetFullPath($root).TrimEnd('\', '/')
$full = [System.IO.Path]::GetFullPath($path)

# Never touch files outside the project.
if (-not $full.StartsWith($root + '\', [System.StringComparison]::OrdinalIgnoreCase)) {
    exit 0
}

$python = Join-Path $root '.venv\Scripts\python.exe'
if (-not (Test-Path -LiteralPath $python)) { Fail "project interpreter not found: $python" }

# Format exactly this file. --force-exclude keeps ruff's exclude rules (e.g. .venv).
# Run through System.Diagnostics.Process so ruff's stderr is captured as plain
# text (PowerShell 5.1 would wrap it in NativeCommandError noise).
$psi = New-Object System.Diagnostics.ProcessStartInfo
$psi.FileName = $python
$psi.Arguments = "-m ruff format --force-exclude -- `"$full`""
$psi.WorkingDirectory = $root
$psi.UseShellExecute = $false
$psi.RedirectStandardOutput = $true
$psi.RedirectStandardError = $true
$proc = [System.Diagnostics.Process]::Start($psi)
$stdoutTask = $proc.StandardOutput.ReadToEndAsync()
$stderrTask = $proc.StandardError.ReadToEndAsync()
$proc.WaitForExit()
if ($proc.ExitCode -ne 0) {
    $details = ($stderrTask.Result + $stdoutTask.Result).Trim()
    Fail "ruff format failed for $full (exit $($proc.ExitCode)): $details"
}
exit 0
