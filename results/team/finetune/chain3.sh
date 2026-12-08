set -x
cd ~/evolutionary-mechanism-design
L=results/team/eval_final_logs
powershell -NoProfile -ExecutionPolicy Bypass -File scripts/start_ollama.ps1 || exit 2
.venv-train/Scripts/python.exe -u scripts/coalition_merge.py --model coder --name coalition-coder-3b-control --ollama-name coalition-coder-control > results/team/finetune/merge_coder_control.log 2>&1 || exit 3
.venv/Scripts/python.exe -u scripts/team_eval.py --tasks all --seeds 0,1 --conditions solo-base,solo-tuned --tuned "qwen2.5-coder:3b=coalition-coder,qwen3:4b-instruct=coalition-qwen3" --out results/team/eval_v2_tuned > $L/eval_v2_tuned.log 2>&1 || exit 4
.venv/Scripts/python.exe -u scripts/team_eval.py --tasks all --seeds 0,1 --conditions solo-base,solo-tuned --tuned "qwen2.5-coder:3b=coalition-coder-control,qwen3:4b-instruct=coalition-qwen3-control" --out results/team/eval_v2_control > $L/eval_v2_control.log 2>&1 || exit 5
.venv/Scripts/python.exe -u scripts/team_eval.py --tasks all --seeds 0,1 --conditions coalition --coalition configs/team_coalition.yaml --out results/team/eval_v2_team > $L/eval_v2_team.log 2>&1 || exit 6
echo CHAIN DONE
