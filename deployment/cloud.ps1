# ProtLoom: push to GitHub, verify locally, prepare data and models on Modal, run the
# real-model smoke test and research pilot, then deploy the private endpoint.
#
#   powershell -NoProfile -ExecutionPolicy Bypass -File deployment\cloud.ps1 -ConfirmBudget
#   powershell -NoProfile -ExecutionPolicy Bypass -File deployment\cloud.ps1 -ConfirmBudget -Only deploy
#
#   powershell -NoProfile -ExecutionPolicy Bypass -File deployment\cloud.ps1 -Only test
#
# -Only takes stage names: github, test, setup, models, data, research, smoke, pilot,
# structures, evidence-pilot, deploy. An unknown name stops the run (exit 2). Local-only
# selections (github, test) need no -ConfirmBudget; any stage that reaches Modal does.
# The optional evidence stages (structures, evidence-pilot) run only when named in -Only.
# Steps are idempotent and stop at the first failure. Output goes to data\cloud\
# (git-ignored): run-<time>.log plus one JSON file per Modal step. Secrets are never
# written to the log; the endpoint access token is stored in data\cloud\access-token.txt.
# -ConfirmBudget means: you checked the usable credit and workspace limits in the Modal
# dashboard and accept metered usage. The script cannot enforce a billing cap.

param(
    [switch]$ConfirmBudget,
    [string[]]$Only = @(),
    [string]$Subset = "yeast",
    [string]$ResearchCutoff = "2022-01-01"
)

$ErrorActionPreference = "Stop"
$Only = @($Only | ForEach-Object { $_ -split "," } | Where-Object { $_ })
$env:PYTHONUTF8 = "1"
$env:PYTHONIOENCODING = "utf-8"
Set-Location (Split-Path -Parent $PSScriptRoot)
$CloudDir = Join-Path (Get-Location) "data\cloud"
New-Item -ItemType Directory -Force -Path $CloudDir | Out-Null
$Log = Join-Path $CloudDir ("run-" + (Get-Date -Format "yyyyMMdd-HHmmss") + ".log")

function Write-Log([string]$Text) {
    Write-Host $Text
    Add-Content -Path $Log -Value $Text -Encoding UTF8
}

function Invoke-Logged([string]$Name, [string]$Command, [switch]$AllowFailure) {
    Write-Log ("`n== " + $Name + "  [" + (Get-Date -Format "HH:mm:ss") + "]")
    Write-Log ("> " + $Command)
    cmd /c ($Command + " 2>&1") | ForEach-Object {
        Write-Host $_
        Add-Content -Path $Log -Value $_ -Encoding UTF8
    }
    $code = $LASTEXITCODE
    if ($code -ne 0) {
        Write-Log ("!! " + $Name + " exited with code " + $code)
        if (-not $AllowFailure) { throw ("Step failed: " + $Name) }
    }
    return $code
}

# Stage names, in run order. "local" stages touch nothing billable; every other stage
# reaches Modal and therefore needs -ConfirmBudget. The optional evidence stages run only
# when named explicitly in -Only, never as part of a default run.
$LocalStages    = @("github", "test")
$MeteredStages  = @("setup", "models", "data", "research", "smoke", "pilot",
                    "structures", "evidence-pilot", "deploy")
$OptionalStages = @("structures", "evidence-pilot")
$AllStages      = $LocalStages + $MeteredStages

function Should-Run([string]$Stage) {
    if ($OptionalStages -contains $Stage) { return $Only -contains $Stage }
    return ($Only.Count -eq 0) -or ($Only -contains $Stage)
}

function Invoke-Modal([string]$Name, [string]$Arguments) {
    $out = "data/cloud/" + $Name + ".json"
    Invoke-Logged $Name ("uv run modal run deployment/modal_app.py " + $Arguments +
        " --confirm-budget --out " + $out) | Out-Null
}

Write-Log ("ProtLoom cloud run " + (Get-Date -Format o))

$unknown = $Only | Where-Object { $AllStages -notcontains $_ }
if ($unknown) {
    Write-Log ("Unknown stage(s): " + ($unknown -join ", ") +
        ". Known stages: " + ($AllStages -join ", ") + ".")
    exit 2
}

$selected = $AllStages | Where-Object { Should-Run $_ }
$metered = $selected | Where-Object { $MeteredStages -contains $_ }
Write-Log ("Stages: " + ($selected -join ", "))
if ($metered -and -not $ConfirmBudget) {
    Write-Log ("Refusing to start: " + ($metered -join ", ") + " reach Modal. Pass " +
        "-ConfirmBudget after checking credit and limits in the Modal dashboard, or " +
        "select only local stages (" + ($LocalStages -join ", ") + ").")
    exit 1
}

# 1. Tools and accounts (no secrets printed)
Invoke-Logged "tools" "git --version && uv --version && node --version && npm.cmd --version" | Out-Null
Invoke-Logged "modal-profile" "uv run modal profile current" | Out-Null

# 2. GitHub (private repository)
if (Should-Run "github") {
    cmd /c "git remote get-url origin >NUL 2>&1"
    if ($LASTEXITCODE -ne 0) {
        if (Get-Command gh -ErrorAction SilentlyContinue) {
            Invoke-Logged "gh-auth" "gh auth status" | Out-Null
            Invoke-Logged "github-create" "gh repo create protloom --private --source=. --remote=origin --push" | Out-Null
        } else {
            Write-Log "!! GitHub CLI not found. Install and sign in once, then rerun with -Only github:"
            Write-Log "   winget install --id GitHub.cli -e ; (new terminal) gh auth login --web"
        }
    } else {
        Invoke-Logged "github-push" "git push -u origin main" | Out-Null
    }
    if (Get-Command gh -ErrorAction SilentlyContinue) {
        Invoke-Logged "github-visibility" "gh repo view --json nameWithOwner,visibility,url" -AllowFailure | Out-Null
    }
}

# 3. Local environment, UI bundle and test suite (Windows verification)
if (Should-Run "test") {
    Invoke-Logged "uv-sync" "uv sync --frozen" | Out-Null
    Invoke-Logged "ui-install" "npm.cmd --prefix ui ci" | Out-Null
    Invoke-Logged "ui-check" "npm.cmd --prefix ui run typecheck && npm.cmd --prefix ui run test" -AllowFailure | Out-Null
    Invoke-Logged "ui-build" "npm.cmd --prefix ui run build" | Out-Null
    # Local failures are logged but do not block the Linux-based cloud steps.
    Invoke-Logged "python-checks" "uv run ruff check . && uv run mypy && uv run pytest -q -p no:cacheprovider" -AllowFailure | Out-Null
    Invoke-Logged "ui-e2e" "npm.cmd --prefix ui run test:e2e" -AllowFailure | Out-Null
} elseif (-not (Test-Path "src\protloom\mcp\static\analysis.html")) {
    Invoke-Logged "ui-build" "npm.cmd --prefix ui ci && npm.cmd --prefix ui run build" | Out-Null
}

# 4. Modal volume and runtime secret
if (Should-Run "setup") {
    Invoke-Logged "volume" "uv run modal volume create protloom-data" -AllowFailure | Out-Null
    $tokenFile = Join-Path $CloudDir "access-token.txt"
    if (-not (Test-Path $tokenFile)) {
        $bytes = New-Object byte[] 32
        [System.Security.Cryptography.RandomNumberGenerator]::Create().GetBytes($bytes)
        Set-Content -Path $tokenFile -Value ([BitConverter]::ToString($bytes) -replace "-", "").ToLower() -Encoding ASCII -NoNewline
    }
    $token = (Get-Content $tokenFile -Raw).Trim()
    Write-Log "`n== secret (values not logged)"
    cmd /c ("uv run modal secret create protloom-runtime PROTLOOM_ACCESS_TOKEN=" + $token +
        " PROTLOOM_PREDICTION_ENABLED=0 --force >NUL 2>&1")
    if ($LASTEXITCODE -ne 0) { Write-Log "!! secret creation failed"; throw "Step failed: secret" }
    Write-Log "secret protloom-runtime set (prediction disabled until the smoke test passes)"
}

# 5. Data, models, research data, smoke test, pilot (metered)
if (Should-Run "models")   { Invoke-Modal "download-models" "--action download-models" }
if (Should-Run "data")     { Invoke-Modal "build-snapshot" ("--action build-snapshot --subset " + $Subset) }
if (Should-Run "research") { Invoke-Modal "build-research" ("--action build-research --subset " + $Subset + " --cutoff " + $ResearchCutoff) }
if (Should-Run "smoke")    { Invoke-Modal "smoke" "--action smoke" }
if (Should-Run "pilot")    {
    Invoke-Modal "pilot" "--action pilot"
    Invoke-Modal "evaluate" "--action evaluate"
    Invoke-Logged "pilot-results" "uv run modal volume get --force protloom-data results/pilot1-yeast data/cloud/" -AllowFailure | Out-Null
}

# 5b. Optional v1.2 evidence research (structure artifact + evidence pilot; metered)
if (Should-Run "structures") { Invoke-Modal "build-structures" "--action build-structures --snapshot-id afdb-yeast-v1" }
if (Should-Run "evidence-pilot") {
    Invoke-Modal "evidence-pilot" "--action pilot --config pilot-yeast-evidence-modal.toml"
    Invoke-Modal "evidence-evaluate" "--action evaluate --config pilot-yeast-evidence-modal.toml"
    Invoke-Logged "evidence-results" "uv run modal volume get --force protloom-data results/pilot1-yeast-evidence data/cloud/" -AllowFailure | Out-Null
}

# 6. Private endpoint with prediction enabled (token required, 1 GPU container max)
if (Should-Run "deploy") {
    $status = 0
    $token = (Get-Content (Join-Path $CloudDir "access-token.txt") -Raw).Trim()
    if ($token -notmatch '^[A-Za-z0-9_-]{32,128}$') { throw "Invalid local deployment token format." }
    cmd /c ("uv run modal secret create protloom-runtime PROTLOOM_ACCESS_TOKEN=" + $token +
        " PROTLOOM_PREDICTION_ENABLED=1 --force >NUL 2>&1")
    if ($LASTEXITCODE -ne 0) { throw "Step failed: secret update" }
    Write-Log "`n== secret updated: prediction enabled"
    $env:PROTLOOM_SERVING_ONLY = "1"
    try {
        Invoke-Logged "deploy" "uv run modal deploy deployment/modal_app.py" | Out-Null
    } finally {
        Remove-Item Env:PROTLOOM_SERVING_ONLY
    }
    $url = (Select-String -Path $Log -Pattern "https://[a-z0-9-]+--protloom-mcp(?!-dev)[a-z0-9.-]*\.modal\.run" |
        Select-Object -Last 1).Matches.Value
    if (-not $url) { throw "Could not find the endpoint URL in the deploy output" }
    Write-Log ("endpoint: " + $url)
    Set-Content -Path (Join-Path $CloudDir "endpoint.txt") -Value $url -Encoding ASCII
    foreach ($path in @("/healthz", "/readyz")) {
        $r = Invoke-WebRequest -UseBasicParsing -TimeoutSec 180 -Uri ($url + $path)
        Write-Log ($path + " " + $r.StatusCode + " " + $r.Content)
    }
    $init = '{"jsonrpc":"2.0","id":1,"method":"initialize","params":{"protocolVersion":"2025-06-18","capabilities":{},"clientInfo":{"name":"protloom-smoke","version":"0"}}}'
    $headers = @{ Authorization = ("Bearer " + $token); Accept = "application/json, text/event-stream" }
    $r = Invoke-WebRequest -UseBasicParsing -TimeoutSec 120 -Method Post -Uri ($url + "/mcp") -Headers $headers -ContentType "application/json" -Body $init
    Write-Log ("mcp initialize " + $r.StatusCode)
    try {
        Invoke-WebRequest -UseBasicParsing -TimeoutSec 60 -Method Post -Uri ($url + "/mcp") -Headers @{ Accept = "application/json, text/event-stream" } -ContentType "application/json" -Body $init | Out-Null
    } catch {
        $status = [int]$_.Exception.Response.StatusCode
        if ($status -notin @(401, 403)) { throw }
        Write-Log "Unauthenticated MCP request rejected ($status)."
    }
    if ($status -notin @(401, 403)) { throw "Unauthenticated MCP request was accepted." }
}

Write-Log ("`nDone " + (Get-Date -Format o) + ". Log: " + $Log)
