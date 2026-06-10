$env:PYTHONPATH='.'
Write-Host "Starting Comprehensive Evaluation on LongBench across 4 datasets..."
python benchmarks/run_comprehensive_eval.py --model Qwen/Qwen2.5-7B-Instruct --budget 0.5 --samples 200
Write-Host "Comprehensive Evaluation complete. See final_comprehensive_results.md"
