# Starts the local Ollama server for coalition if it is not running yet.
# Two models fit on the GPU together and each serves two streams at once.
$url = "http://127.0.0.1:11434/api/version"

function Get-OllamaVersion {
    try { (Invoke-RestMethod -Uri $url -TimeoutSec 2).version } catch { $null }
}

$version = Get-OllamaVersion
if (-not $version) {
    $env:OLLAMA_NUM_PARALLEL = "2"
    $env:OLLAMA_MAX_LOADED_MODELS = "2"
    $env:OLLAMA_KEEP_ALIVE = "30m"
    # llama.cpp keeps old prompts in RAM, 8 GB per model by default, and a long tuning run filled the machine
    $env:LLAMA_ARG_CACHE_RAM = "1024"
    $exe = Join-Path $HOME "tools\ollama\ollama.exe"
    Start-Process -FilePath $exe -ArgumentList "serve" -WindowStyle Hidden
    for ($i = 0; $i -lt 30 -and -not $version; $i++) {
        Start-Sleep -Seconds 1
        $version = Get-OllamaVersion
    }
}
if ($version) { Write-Output "Ollama $version at http://127.0.0.1:11434" } else { Write-Output "Ollama did not start"; exit 1 }
