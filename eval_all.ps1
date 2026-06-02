$env:PYTHONPATH='.'
Write-Host "Running Evaluations on LongBench (hotpotqa) with 20 samples..."

python benchmarks/longbench_runner.py --model Qwen/Qwen2.5-0.5B-Instruct --samples 20 --policy full
python benchmarks/longbench_runner.py --model Qwen/Qwen2.5-0.5B-Instruct --samples 20 --policy h2o --budget 0.5
python benchmarks/longbench_runner.py --model Qwen/Qwen2.5-0.5B-Instruct --samples 20 --policy snapkv --budget 0.5
python benchmarks/longbench_runner.py --model Qwen/Qwen2.5-0.5B-Instruct --samples 20 --policy subkv --budget 0.5

Write-Host "Evaluations Complete."
