$ErrorActionPreference = "Stop"

$RepoRoot = Split-Path -Parent $PSScriptRoot
$AiDir = Join-Path $RepoRoot "ai"

function Invoke-Step {
    param(
        [string]$Name,
        [scriptblock]$Action
    )
    Write-Host "==> $Name" -ForegroundColor Cyan
    & $Action
    if ($LASTEXITCODE -ne 0) {
        Write-Host "FAILED: $Name (exit code $LASTEXITCODE)" -ForegroundColor Red
        exit $LASTEXITCODE
    }
}

Push-Location $RepoRoot
try {
    Invoke-Step "Secret check (.env tracked or sk- key pattern)" {
        $trackedEnv = git -c core.quotepath=false ls-files | Where-Object { $_ -match '(^|/)\.env($|\.)' -and $_ -notmatch '\.env\.example$' }
        if ($trackedEnv) {
            Write-Host "Found tracked .env file(s):" -ForegroundColor Red
            $trackedEnv | ForEach-Object { Write-Host "  $_" -ForegroundColor Red }
            $global:LASTEXITCODE = 1
            return
        }

        $trackedFiles = git -c core.quotepath=false ls-files | Where-Object {
            $_ -notmatch '\.(lock|png|jpg|jpeg|gif|ico|pdf)$'
        }
        $secretMatches = @()
        foreach ($file in $trackedFiles) {
            if (Test-Path -LiteralPath $file -PathType Leaf) {
                $hits = Select-String -LiteralPath $file -Pattern 'sk-[A-Za-z0-9_-]{16,}' -AllMatches
                if ($hits) {
                    $secretMatches += $hits
                }
            }
        }
        if ($secretMatches.Count -gt 0) {
            Write-Host "Potential API key detected:" -ForegroundColor Red
            $secretMatches | ForEach-Object { Write-Host "  $($_.Path):$($_.LineNumber)" -ForegroundColor Red }
            $global:LASTEXITCODE = 1
            return
        }
        $global:LASTEXITCODE = 0
    }

    Invoke-Step "Content JSON syntax check" {
        $contentDir = Join-Path $RepoRoot "content"
        if (Test-Path $contentDir) {
            $jsonFiles = Get-ChildItem -Path $contentDir -Filter "*.json" -Recurse -File
            foreach ($jf in $jsonFiles) {
                try {
                    Get-Content -Raw -Encoding UTF8 $jf.FullName | ConvertFrom-Json | Out-Null
                } catch {
                    Write-Host "Invalid JSON in $($jf.FullName): $_" -ForegroundColor Red
                    $global:LASTEXITCODE = 1
                    return
                }
            }
        }
        $global:LASTEXITCODE = 0
    }

    Push-Location $AiDir
    try {
        Invoke-Step "uv sync --locked" { uv sync --locked }
        Invoke-Step "ruff check" { uv run ruff check }
        Invoke-Step "ruff format --check" { uv run ruff format --check }
        Invoke-Step "pyright" { uv run pyright }
        Invoke-Step "pytest" { uv run pytest }
        Invoke-Step "import-linter" { uv run lint-imports }
    } finally {
        Pop-Location
    }

    Write-Host "All checks passed." -ForegroundColor Green
} finally {
    Pop-Location
}
