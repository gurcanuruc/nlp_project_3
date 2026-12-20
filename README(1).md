# NLP Project III: Long Document Summarization with Map-Reduce

Local Map-Reduce summarization with Ollama, evaluated with ROUGE.

- Model: qwen2.5:3b (Q4_K_M), Ollama 0.40.21
- num_ctx 4096, temperature 0, seed 42
- Dataset: ccdv/govreport-summarization (test split, first report with 10k-14k tokens)

## Run
```
ollama pull qwen2.5:3b
pip install -r requirements.txt
python summarize.py --chunk-tokens 1500
python summarize.py --chunk-tokens 1500 --part-tokens 8000
python summarize.py --chunk-tokens 2500 --part-tokens 8000
python summarize.py --chunk-tokens 1500 --shuffle
```

Results are saved as results_*.json (copies used in the report are in `results/`). The technical report is in `report.pdf`.
