$ErrorActionPreference = "Stop"

$repoRoot = Split-Path -Parent $PSScriptRoot
$tempDir = Join-Path $repoRoot "tmp\latex"
$outputDir = Join-Path $repoRoot "output\pdf"
$target = Join-Path $outputDir "decision_impact_memory_report.pdf"
$pdflatexOutputArg = "-output-directory=$tempDir"

New-Item -ItemType Directory -Force $tempDir | Out-Null
New-Item -ItemType Directory -Force $outputDir | Out-Null

Push-Location $repoRoot
try {
    & pdflatex -interaction=nonstopmode -halt-on-error -file-line-error `
        $pdflatexOutputArg paper/main.tex
    if ($LASTEXITCODE -ne 0) { throw "Initial pdflatex pass failed" }

    & bibtex (Join-Path $tempDir "main")
    if ($LASTEXITCODE -ne 0) { throw "BibTeX pass failed" }

    & pdflatex -interaction=nonstopmode -halt-on-error -file-line-error `
        $pdflatexOutputArg paper/main.tex
    if ($LASTEXITCODE -ne 0) { throw "Second pdflatex pass failed" }

    & pdflatex -interaction=nonstopmode -halt-on-error -file-line-error `
        $pdflatexOutputArg paper/main.tex
    if ($LASTEXITCODE -ne 0) { throw "Final pdflatex pass failed" }

    Copy-Item -LiteralPath (Join-Path $tempDir "main.pdf") -Destination $target -Force
}
finally {
    Pop-Location
}

Write-Output $target
