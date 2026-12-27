# Prepare ProtLoom reference data and models on Modal. Select smoke, publish, research,
# pilot or deploy explicitly when needed.
#
#   powershell -NoProfile -ExecutionPolicy Bypass -File deployment\cloud.ps1 -ConfirmBudget
#   powershell -NoProfile -ExecutionPolicy Bypass -File deployment\cloud.ps1 -ConfirmBudget -Only deploy
#
#   powershell -NoProfile -ExecutionPolicy Bypass -File deployment\cloud.ps1 -Only test
#
# -Only takes the stage names below. An unknown name stops the run (exit 2).
# The test stage runs locally. Modal stages require -ConfirmBudget.
# The optional evidence stages (structures, evidence-pilot) run only when named in -Only.
# Output goes to data\cloud\
# (git-ignored): run-<time>.log plus one JSON file per Modal step. Secrets are never
# written to the log; the endpoint access token is stored in data\cloud\access-token.txt.
# -ConfirmBudget means: you checked the usable credit and workspace limits in the Modal
# dashboard and accept metered usage. The script cannot enforce a billing cap.

param(
    [switch]$ConfirmBudget,
    [string[]]$Only = @("test", "setup", "data"),
    [ValidateSet("yeast", "human", "full", "swissprot")][string]$Subset = "yeast",
    [ValidatePattern('^\d{4}-\d{2}-\d{2}$')][string]$ResearchCutoff = "2022-01-01",
    [ValidatePattern('^[A-Za-z0-9][A-Za-z0-9_.-]*$')][string]$PublishSnapshot
)

$ErrorActionPreference = "Stop"
$Only = @($Only | ForEach-Object { $_ -split "," } | ForEach-Object { $_.Trim() } | Where-Object { $_ })
if (!$Only.Count) { throw "Select at least one stage with -Only." }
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

function Set-RuntimeSecret([bool]$EnablePrediction) {
    $tokenFile = Join-Path $CloudDir "access-token.txt"
    $token = (Get-Content -LiteralPath $tokenFile -Raw).Trim()
    if ($token -notmatch '^[A-Za-z0-9_-]{32,128}$') { throw "Invalid local deployment token format." }
    $payload = Join-Path $CloudDir (".modal-secret-" + [guid]::NewGuid() + ".json")
    try {
        @{
            PROTLOOM_ACCESS_TOKEN = $token
            PROTLOOM_PREDICTION_ENABLED = ([int]$EnablePrediction).ToString()
        } | ConvertTo-Json -Compress | Set-Content -LiteralPath $payload -Encoding ASCII
        uv run modal secret create protloom-runtime --from-json $payload --force *> $null
        if ($LASTEXITCODE -ne 0) { throw "Step failed: runtime secret" }
    } finally {
        Remove-Item -LiteralPath $payload -ErrorAction SilentlyContinue
    }
}

$LocalStages    = @("test")
$MeteredStages  = @("setup", "models", "data", "train-mlp", "smoke", "publish", "research", "pilot",
                    "structures", "evidence-pilot", "deploy")
$AllStages      = $LocalStages + $MeteredStages

function Invoke-Modal([string]$Name, [string]$Arguments) {
    $out = "data/cloud/" + $Name + ".json"
    Invoke-Logged $Name ("uv run modal run deployment/modal_operations.py " + $Arguments +
        " --confirm-budget --out " + $out) | Out-Null
}

Write-Log ("ProtLoom cloud run " + (Get-Date -Format o))

$unknown = $Only | Where-Object { $AllStages -notcontains $_ }
if ($unknown) {
    Write-Log ("Unknown stage(s): " + ($unknown -join ", ") +
        ". Known stages: " + ($AllStages -join ", ") + ".")
    exit 2
}

$selected = @($AllStages | Where-Object { $Only -contains $_ })
if (($selected -contains "publish" -or $selected -contains "train-mlp") -and -not $PublishSnapshot) {
    throw "Pass -PublishSnapshot with the validated snapshot ID for train-mlp or publish."
}
$metered = $selected | Where-Object { $MeteredStages -contains $_ }
Write-Log ("Stages: " + ($selected -join ", "))
if ($metered -and -not $ConfirmBudget) {
    Write-Log ("Refusing to start: " + ($metered -join ", ") + " reach Modal. Pass " +
        "-ConfirmBudget after checking credit and limits in the Modal dashboard, or " +
        "select only local stages (" + ($LocalStages -join ", ") + ").")
    exit 1
}

# Tools and accounts
Invoke-Logged "tools" "git --version && uv --version" | Out-Null
if ($metered) {
    Invoke-Logged "modal-profile" "uv run modal profile current" | Out-Null
}

if ($selected -contains "test") {
    Invoke-Logged "uv-sync" "uv sync --frozen" | Out-Null
}
if ($selected -contains "test" -or $selected -contains "deploy") {
    Invoke-Logged "ui-install" "npm.cmd --prefix ui ci" | Out-Null
    Invoke-Logged "ui-build" "npm.cmd --prefix ui run build" | Out-Null
}
if ($selected -contains "test") {
    Invoke-Logged "ui-check" "npm.cmd --prefix ui run typecheck && npm.cmd --prefix ui run test" | Out-Null
    Invoke-Logged "python-checks" "uv run ruff check . && uv run mypy && uv run pytest -q -p no:cacheprovider" | Out-Null
    Invoke-Logged "ui-e2e" "npm.cmd --prefix ui run test:e2e" | Out-Null
}

# Modal volume and runtime secret
if ($selected -contains "setup") {
    Invoke-Logged "volume" "uv run modal volume create protloom-data" -AllowFailure | Out-Null
    $tokenFile = Join-Path $CloudDir "access-token.txt"
    if (-not (Test-Path $tokenFile)) {
        $bytes = New-Object byte[] 32
        [System.Security.Cryptography.RandomNumberGenerator]::Create().GetBytes($bytes)
        Set-Content -Path $tokenFile -Value ([BitConverter]::ToString($bytes) -replace "-", "").ToLower() -Encoding ASCII -NoNewline
    }
    Set-RuntimeSecret $false
    Write-Log "secret protloom-runtime set (prediction disabled until the smoke test passes)"
}

# Data, models, smoke test and research pilot
if ($selected -contains "models")   { Invoke-Modal "download-models" "--action download-models" }
if ($selected -contains "data")     { Invoke-Modal "build-snapshot" ("--action build-snapshot --subset " + $Subset) }
if ($selected -contains "data" -and $selected -notcontains "publish") {
    Write-Log "Snapshot staged. Verify build-snapshot.json and select publish explicitly before continuing."
}
if ($selected -contains "train-mlp") {
    Invoke-Modal "train-mlp" ("--action train-mlp --snapshot-id " + $PublishSnapshot)
}
if ($selected -contains "smoke") {
    $smokeArguments = "--action smoke"
    if ($PublishSnapshot) { $smokeArguments += " --snapshot-id " + $PublishSnapshot }
    Invoke-Modal "smoke" $smokeArguments
}
if ($selected -contains "publish")  { Invoke-Modal "publish" ("--action publish --snapshot-id " + $PublishSnapshot) }
if ($selected -contains "research") { Invoke-Modal "build-research" ("--action build-research --subset " + $Subset + " --cutoff " + $ResearchCutoff) }
if ($selected -contains "pilot")    {
    Invoke-Modal "pilot" "--action pilot"
    Invoke-Modal "evaluate" "--action evaluate"
    Invoke-Logged "pilot-results" "uv run modal volume get --force protloom-data results/pilot1-yeast-feature-v2 data/cloud/" -AllowFailure | Out-Null
}

# Optional evidence research
if ($selected -contains "structures") { Invoke-Modal "build-structures" "--action build-structures --snapshot-id afdb-yeast-v1" }
if ($selected -contains "evidence-pilot") {
    Invoke-Modal "evidence-pilot" "--action pilot --config pilot-yeast-evidence-modal.toml"
    Invoke-Modal "evidence-evaluate" "--action evaluate --config pilot-yeast-evidence-modal.toml"
    Invoke-Logged "evidence-results" "uv run modal volume get --force protloom-data results/pilot1-yeast-evidence-feature-v2 data/cloud/" -AllowFailure | Out-Null
}

# Private deployment
if ($selected -contains "deploy") {
    $status = 0
    $token = (Get-Content (Join-Path $CloudDir "access-token.txt") -Raw).Trim()
    Set-RuntimeSecret $true
    Write-Log "`n== secret updated: prediction enabled"
    Invoke-Logged "deploy" "uv run modal deploy deployment/modal_app.py" | Out-Null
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
