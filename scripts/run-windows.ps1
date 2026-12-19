# Run T-Inkling 2 Mini Prime with the tested settings (Windows, PowerShell).
# usage: scripts\run-windows.ps1 -Model C:\models\T-Inkling-2-Mini-Prime.gguf [-Context 32768] [-Server path\to\llama-server.exe] [-Spec ngram|off] [-RamExperts 0-24] [-Prompts gpu|cpu] [-Kv q8_0|q4_0] [-Threads N]
param(
  [Parameter(Mandatory = $true)][string]$Model,
  [int]$Context = 32768,
  [string]$Server = ".\build\bin\Release\llama-server.exe",
  [string]$Mmproj = "",
  [int]$Port = 8080,
  [ValidateSet("ngram", "off")][string]$Spec = "ngram",
  [ValidateRange(0, 24)][int]$RamExperts = 0,
  [string]$Prompts = "",
  [ValidateSet("q8_0", "q4_0")][string]$Kv = "q8_0",
  [int]$Threads = 0
)
if (-not (Test-Path $Server)) { Write-Error "llama-server.exe from the TernaryNet fork not found: $Server"; exit 1 }
if (-not $Mmproj) { $Mmproj = Join-Path (Split-Path $Model) "mmproj-Inkling-2-Mini-Q8_0.gguf" }
$argsList = @("-m", $Model, "-ngl", "99", "-fa", "on", "-c", "$Context", "-np", "1", "-ctk", $Kv, "-ctv", $Kv, "--jinja",
  "--temp", "0.6", "--top-p", "1.0", "--top-k", "0", "--min-p", "0.0", "--alias", "t-inkling-2-mini-prime", "--host", "127.0.0.1", "--port", "$Port")
if (Test-Path $Mmproj) { $argsList += @("--mmproj", $Mmproj) }
# -RamExperts N: expert weights of N layers in system RAM (non-loop layers 0-5, 18-23 first). See docs/MEMORY.md.
if ($RamExperts -gt 0) {
  $layers = (@(0,1,2,3,4,5,18,19,20,21,22,23,6,7,8,9,10,11,12,13,14,15,16,17) | Select-Object -First $RamExperts) -join "|"
  $argsList += @("-ot", "blk\.($layers)\.ffn_.*_exps\.weight=CPU")
  # -Prompts gpu (default up to 17 layers): the RAM experts are copied to the GPU while a prompt is read (hundreds of
  # tokens/s), with -ub 256 and CUDA graphs off. -Prompts cpu (--no-op-offload): less VRAM, about 10 tokens/s.
  if (-not $Prompts) { $Prompts = if ($RamExperts -le 17) { "gpu" } else { "cpu" } }
  if ($Prompts -eq "gpu") { $argsList += @("-ub", "256"); $env:GGML_CUDA_DISABLE_GRAPHS = "1" } else { $argsList += @("--no-op-offload") }
  if ($Threads -le 0) { $Threads = [Math]::Max(1, [Math]::Min(16, [int]([Environment]::ProcessorCount / 2))) }
  $argsList += @("-t", "$Threads")   # too many threads slow the RAM experts sharply when the CPU is busy
}
if ($Spec -eq "ngram") { $argsList += @("--spec-type", "ngram-mod", "--spec-ngram-mod-n-match", "24", "--spec-ngram-mod-n-min", "48", "--spec-ngram-mod-n-max", "64") }   # lossless n-gram speculative decoding
Write-Host "Chat page: http://127.0.0.1:$Port   API: http://127.0.0.1:$Port/v1"
& $Server @argsList @args
