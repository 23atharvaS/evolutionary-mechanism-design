#!/usr/bin/env bash
# Named vs paid runs, one stage at a time, from Git Bash:
#   bash scripts/run_named_vs_paid.sh check         # Ollama version and model IDs only
#   bash scripts/run_named_vs_paid.sh llama         # E1, E1c, E1b and E2 on Llama (about 25 min)
#   bash scripts/run_named_vs_paid.sh probe_llama   # comprehension probe on Llama
#   bash scripts/run_named_vs_paid.sh others        # E1 on Gemma and Qwen, after the Llama analysis (about 75 min)
#   bash scripts/run_named_vs_paid.sh probe_others  # comprehension probe on Gemma and Qwen
# Every stage starts with the model check and stops at the first error.
# Each run writes its own folder results/named_vs_paid/<config>/<model>.
set -euo pipefail
cd "$(dirname "$0")/.."
OLLAMA=~/tools/ollama/ollama.exe
PY=.venv/Scripts/python
OUT=results/named_vs_paid

check() {
  local version list
  version=$("$OLLAMA" -v)
  [[ $version == *"ollama version is 0.34.4"* ]] || { echo "need ollama 0.34.4, got: $version"; exit 1; }
  list=$("$OLLAMA" list)
  for pair in "llama3.2:3b a80c4f17acd5" "gemma3:4b a2af6cc3eb7f" "qwen3:4b 359d7dd4bcda"; do
    read -r name id <<< "$pair"
    echo "$list" | awk -v n="$name" -v i="$id" '$1 == n && $2 == i {ok = 1} END {exit !ok}' \
      || { echo "$name is not $id:"; echo "$list"; exit 1; }
  done
  echo "ollama 0.34.4 and model IDs ok"
}

llama() {
  $PY -m evomech run configs/nvp_ipd_rules.yaml --populations llama --out $OUT/nvp_ipd_rules/llama
  $PY -m evomech run configs/nvp_ipd_compiled.yaml --populations llama --out $OUT/nvp_ipd_compiled/llama
  $PY -m evomech run configs/nvp_pgg_rules.yaml --populations llama --out $OUT/nvp_pgg_rules/llama
  $PY -m evomech run configs/nvp_pgg_compiled.yaml --populations llama --out $OUT/nvp_pgg_compiled/llama
  # after nvp_ipd_rules, so its llama x bonus/fine/contract cells replay from the cache
  $PY -m evomech run configs/nvp_controls_ipd.yaml --populations llama,llama-net --out $OUT/nvp_controls_ipd/llama
  $PY -m evomech run configs/nvp_controls_pgg.yaml --populations llama --out $OUT/nvp_controls_pgg/llama
  # E1b plays from copies of the search caches, never the originals
  [ -f $OUT/evolved_ipd_cache.sqlite ] || cp results/evolve_ipd/cache.sqlite $OUT/evolved_ipd_cache.sqlite
  [ -f $OUT/evolved_pgg_cache.sqlite ] || cp results/evolve_pgg/cache.sqlite $OUT/evolved_pgg_cache.sqlite
  $PY -m evomech run configs/nvp_evolved_ipd.yaml --populations llama,llama-compiled --out $OUT/nvp_evolved_ipd/llama
  $PY -m evomech run configs/nvp_evolved_pgg.yaml --populations llama,llama-compiled --out $OUT/nvp_evolved_pgg/llama
  $PY -m evomech run configs/number_one.yaml --populations llama --out $OUT/number_one/llama
}

others() {
  for model in gemma qwen; do
    $PY -m evomech run configs/nvp_ipd_rules.yaml --populations $model --out $OUT/nvp_ipd_rules/$model
    $PY -m evomech run configs/nvp_ipd_compiled.yaml --populations $model --out $OUT/nvp_ipd_compiled/$model
    $PY -m evomech run configs/nvp_pgg_rules.yaml --populations $model --out $OUT/nvp_pgg_rules/$model
    $PY -m evomech run configs/nvp_pgg_compiled.yaml --populations $model --out $OUT/nvp_pgg_compiled/$model
  done
}

stage=${1:-}
case $stage in
  check) check ;;
  llama) check; llama ;;
  probe_llama) check; $PY scripts/comprehension_probe.py --model llama3.2:3b ;;
  others) check; others ;;
  probe_others) check; $PY scripts/comprehension_probe.py --model gemma3:4b; $PY scripts/comprehension_probe.py --model qwen3:4b ;;
  *) echo "usage: bash scripts/run_named_vs_paid.sh check|llama|probe_llama|others|probe_others"; exit 2 ;;
esac
echo "stage $stage done"
