# Run T-Inkling 2 Mini Prime with the tested settings (Windows, PowerShell).
# usage: scripts\run-windows.ps1 -Model C:\models\T-Inkling-2-Mini-Prime.gguf [-Context 32768] [-Server path\to\llama-server.exe] [-Spec ngram|off]
param(
  [Parameter(Mandatory = $true)][string]$Model,
  [int]$Context = 32768,
  [string]$Server = ".\build\bin\Release\llama-server.exe",
  [string]$Mmproj = "",
  [int]$Port = 8080,
  [ValidateSet("ngram", "off")][string]$Spec = "ngram"
)
if (-not (Test-Path $Server)) { Write-Error "llama-server.exe from the TernaryNet fork not found: $Server"; exit 1 }
if (-not $Mmproj) { $Mmproj = Join-Path (Split-Path $Model) "mmproj-Inkling-2-Mini-Q8_0.gguf" }
$argsList = @("-m", $Model, "-ngl", "99", "-fa", "on", "-c", "$Context", "-np", "1", "-ctk", "q8_0", "-ctv", "q8_0", "--jinja",
  "--temp", "0.6", "--top-p", "1.0", "--top-k", "0", "--min-p", "0.0", "--alias", "t-inkling-2-mini-prime", "--host", "127.0.0.1", "--port", "$Port")
if (Test-Path $Mmproj) { $argsList += @("--mmproj", $Mmproj) }
if ($Spec -eq "ngram") { $argsList += @("--spec-type", "ngram-mod", "--spec-ngram-mod-n-match", "24", "--spec-ngram-mod-n-min", "48", "--spec-ngram-mod-n-max", "64") }   # lossless n-gram speculative decoding
Write-Host "Chat page: http://127.0.0.1:$Port   API: http://127.0.0.1:$Port/v1"
& $Server @argsList @args
