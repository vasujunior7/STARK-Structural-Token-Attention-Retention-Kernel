$env:PYTHONPATH='.'
Write-Host "Running remaining samples for LongBench..."

python benchmarks/longbench_runner.py --model Qwen/Qwen2.5-7B-Instruct --policy full
python benchmarks/longbench_runner.py --model Qwen/Qwen2.5-7B-Instruct --policy h2o --budget 0.5
python benchmarks/longbench_runner.py --model Qwen/Qwen2.5-7B-Instruct --policy snapkv --budget 0.5
python benchmarks/longbench_runner.py --model Qwen/Qwen2.5-7B-Instruct --policy subkv --budget 0.5

Write-Host "Done evaluating remaining samples."
