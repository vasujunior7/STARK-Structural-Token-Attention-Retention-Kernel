$env:PYTHONPATH='.'
Write-Host "Running next 10 samples (offset 10) for LongBench..."

python benchmarks/longbench_runner.py --model Qwen/Qwen2.5-0.5B-Instruct --samples 10 --offset 10 --policy full
python benchmarks/longbench_runner.py --model Qwen/Qwen2.5-0.5B-Instruct --samples 10 --offset 10 --policy h2o --budget 0.5
python benchmarks/longbench_runner.py --model Qwen/Qwen2.5-0.5B-Instruct --samples 10 --offset 10 --policy snapkv --budget 0.5
python benchmarks/longbench_runner.py --model Qwen/Qwen2.5-0.5B-Instruct --samples 10 --offset 10 --policy subkv --budget 0.5

Write-Host "Done evaluating next 10 samples."
