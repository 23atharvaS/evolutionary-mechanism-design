set -x
cd ~/evolutionary-mechanism-design
L=results/team/eval_final_logs
.venv/Scripts/python.exe -u scripts/team_eval.py --tasks all --seeds 0,1 --conditions coalition --coalition configs/team_ft_coder.yaml --out results/team/eval_ftcoder > $L/eval_ftcoder.log 2>&1 || exit 1
taskkill //F //IM ollama.exe; taskkill //F //IM llama-server.exe; sleep 10
.venv-train/Scripts/python.exe -u scripts/coalition_train.py --model qwen3 --epochs 2 --lr 5e-5 --name coalition-qwen3-4b-gentle > results/team/finetune/train_qwen3_gentle.log 2>&1 || exit 2
powershell -NoProfile -ExecutionPolicy Bypass -File scripts/start_ollama.ps1 || exit 3
.venv-train/Scripts/python.exe -u scripts/coalition_merge.py --model qwen3 --name coalition-qwen3-4b-gentle > results/team/finetune/merge_qwen3_gentle.log 2>&1 || exit 4
.venv/Scripts/python.exe -u scripts/team_eval.py --tasks all --seeds 0,1 --conditions solo-base,solo-tuned --tuned qwen3:4b-instruct=coalition-qwen3-4b-gentle --out results/team/eval_gentle > $L/eval_gentle.log 2>&1 || exit 5
echo CHAIN DONE
