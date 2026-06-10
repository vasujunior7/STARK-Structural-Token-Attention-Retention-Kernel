$env:PYTHONPATH='.'
Write-Host "Running Evaluations on LongBench (hotpotqa) with 3B model and 75% budget..."

python benchmarks/longbench_runner.py --model Qwen/Qwen2.5-3B-Instruct --policy full
python benchmarks/longbench_runner.py --model Qwen/Qwen2.5-3B-Instruct --policy h2o --budget 0.75
python benchmarks/longbench_runner.py --model Qwen/Qwen2.5-3B-Instruct --policy snapkv --budget 0.75
python benchmarks/longbench_runner.py --model Qwen/Qwen2.5-3B-Instruct --policy subkv --budget 0.75
python benchmarks/longbench_runner.py --model Qwen/Qwen2.5-3B-Instruct --policy graph --budget 0.75

Write-Host "Evaluations Complete."
