# Named vs paid runs, one stage at a time (same commands as scripts/run_named_vs_paid.sh):
#   .\scripts\run_named_vs_paid.ps1 check          # Ollama version and model IDs only
#   .\scripts\run_named_vs_paid.ps1 llama          # E1, E1c, E1b and E2 on Llama (about 25 min)
#   .\scripts\run_named_vs_paid.ps1 probe_llama    # comprehension probe on Llama
#   .\scripts\run_named_vs_paid.ps1 others         # E1 on Gemma and Qwen, after the Llama analysis (about 75 min)
#   .\scripts\run_named_vs_paid.ps1 probe_others   # comprehension probe on Gemma and Qwen
# Every stage starts with the model check and stops at the first error.
# Each run writes its own folder results\named_vs_paid\<config>\<model>.
param([Parameter(Mandatory = $true)][ValidateSet("check", "llama", "probe_llama", "others", "probe_others")][string]$Stage)
$ErrorActionPreference = "Stop"
Set-Location (Split-Path $PSScriptRoot)
$ollama = "$HOME\tools\ollama\ollama.exe"
$py = ".venv\Scripts\python.exe"
$out = "results\named_vs_paid"

function Step($cmd) {
    & $py @cmd
    if ($LASTEXITCODE -ne 0) { throw "failed: $cmd" }
}

function Check {
    $version = (& $ollama -v) -join "`n"
    if ($version -notmatch "ollama version is 0\.34\.4") { throw "need ollama 0.34.4, got: $version" }
    $list = & $ollama list
    if ($LASTEXITCODE -ne 0) { throw "ollama list failed" }
    $rows = $list | ForEach-Object { ($_ -split "\s+")[0..1] -join " " }
    foreach ($pair in "llama3.2:3b a80c4f17acd5", "gemma3:4b a2af6cc3eb7f", "qwen3:4b 359d7dd4bcda") {
        if ($rows -notcontains $pair) { throw "model is not $pair`n$($list -join "`n")" }
    }
    "ollama 0.34.4 and model IDs ok"
}

function Llama {
    Step @("-m", "evomech", "run", "configs\nvp_ipd_rules.yaml", "--populations", "llama", "--out", "$out\nvp_ipd_rules\llama")
    Step @("-m", "evomech", "run", "configs\nvp_ipd_compiled.yaml", "--populations", "llama", "--out", "$out\nvp_ipd_compiled\llama")
    Step @("-m", "evomech", "run", "configs\nvp_pgg_rules.yaml", "--populations", "llama", "--out", "$out\nvp_pgg_rules\llama")
    Step @("-m", "evomech", "run", "configs\nvp_pgg_compiled.yaml", "--populations", "llama", "--out", "$out\nvp_pgg_compiled\llama")
    # after nvp_ipd_rules, so its llama x bonus/fine/contract cells replay from the cache
    Step @("-m", "evomech", "run", "configs\nvp_controls_ipd.yaml", "--populations", "llama,llama-net", "--out", "$out\nvp_controls_ipd\llama")
    Step @("-m", "evomech", "run", "configs\nvp_controls_pgg.yaml", "--populations", "llama", "--out", "$out\nvp_controls_pgg\llama")
    # E1b plays from copies of the search caches, never the originals
    if (-not (Test-Path "$out\evolved_ipd_cache.sqlite")) { Copy-Item results\evolve_ipd\cache.sqlite "$out\evolved_ipd_cache.sqlite" }
    if (-not (Test-Path "$out\evolved_pgg_cache.sqlite")) { Copy-Item results\evolve_pgg\cache.sqlite "$out\evolved_pgg_cache.sqlite" }
    Step @("-m", "evomech", "run", "configs\nvp_evolved_ipd.yaml", "--populations", "llama,llama-compiled", "--out", "$out\nvp_evolved_ipd\llama")
    Step @("-m", "evomech", "run", "configs\nvp_evolved_pgg.yaml", "--populations", "llama,llama-compiled", "--out", "$out\nvp_evolved_pgg\llama")
    Step @("-m", "evomech", "run", "configs\number_one.yaml", "--populations", "llama", "--out", "$out\number_one\llama")
}

function Others {
    foreach ($model in "gemma", "qwen") {
        Step @("-m", "evomech", "run", "configs\nvp_ipd_rules.yaml", "--populations", $model, "--out", "$out\nvp_ipd_rules\$model")
        Step @("-m", "evomech", "run", "configs\nvp_ipd_compiled.yaml", "--populations", $model, "--out", "$out\nvp_ipd_compiled\$model")
        Step @("-m", "evomech", "run", "configs\nvp_pgg_rules.yaml", "--populations", $model, "--out", "$out\nvp_pgg_rules\$model")
        Step @("-m", "evomech", "run", "configs\nvp_pgg_compiled.yaml", "--populations", $model, "--out", "$out\nvp_pgg_compiled\$model")
    }
}

Check
switch ($Stage) {
    "llama" { Llama }
    "probe_llama" { Step @("scripts\comprehension_probe.py", "--model", "llama3.2:3b") }
    "others" { Others }
    "probe_others" {
        Step @("scripts\comprehension_probe.py", "--model", "gemma3:4b")
        Step @("scripts\comprehension_probe.py", "--model", "qwen3:4b")
    }
}
"stage $Stage done"
