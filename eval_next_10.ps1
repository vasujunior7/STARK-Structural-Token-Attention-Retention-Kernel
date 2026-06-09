$env:PYTHONPATH='.'
Write-Host "Running Evaluations on LongBench (hotpotqa)..."

python benchmarks/longbench_runner.py --model Qwen/Qwen2.5-0.5B-Instruct --policy full --samples 10
python benchmarks/longbench_runner.py --model Qwen/Qwen2.5-0.5B-Instruct --policy h2o --budget 0.5 --samples 10
python benchmarks/longbench_runner.py --model Qwen/Qwen2.5-0.5B-Instruct --policy snapkv --budget 0.5 --samples 10
python benchmarks/longbench_runner.py --model Qwen/Qwen2.5-0.5B-Instruct --policy subkv --budget 0.5 --samples 10
python benchmarks/longbench_runner.py --model Qwen/Qwen2.5-0.5B-Instruct --policy graph --budget 0.5 --samples 10

Write-Host "Evaluations Complete."
