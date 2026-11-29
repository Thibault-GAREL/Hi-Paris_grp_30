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
    Write-Host "main.pdf: $pages page(s), body on pages 1-2, appendix from page 3"
    Write-Host "2-page version (contest limit): pages 1 and 2 only, see paper\Methodological_Note_Team_Stonks_2pages.pdf"
}
Select-String -Path main.log -Pattern "Overfull|undefined" | ForEach-Object { Write-Host $_.Line }
