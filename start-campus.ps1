$ErrorActionPreference = "Stop"
Set-Location -LiteralPath $PSScriptRoot
$python = Join-Path $PSScriptRoot ".venv/Scripts/python.exe"
if (!(Test-Path -LiteralPath $python)) {
    throw "Create .venv and install requirements.txt first. See README.md."
}
& $python -X utf8 app/app.py @args
exit $LASTEXITCODE
