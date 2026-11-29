# Build the 2-page scientific paper: pdflatex, bibtex, pdflatex x2, then check the page count.
# Usage, from paper\scientific_paper:  .\_compile.ps1
$ErrorActionPreference = "Stop"
Set-Location $PSScriptRoot
pdflatex -interaction=nonstopmode -halt-on-error main.tex | Out-Null
bibtex main | Out-Null
pdflatex -interaction=nonstopmode main.tex | Out-Null
pdflatex -interaction=nonstopmode main.tex | Out-Null
$log = Get-Content main.log -Raw
if ($log -match "Output written on main.pdf \((\d+) page") {
    $pages = [int]$Matches[1]
    Write-Host "main.pdf: $pages page(s)"
    if ($pages -gt 2) { Write-Error "The paper must fit on 2 pages (rule: exceeding disqualifies the team)" }
}
Select-String -Path main.log -Pattern "Overfull|undefined" | ForEach-Object { Write-Host $_.Line }
