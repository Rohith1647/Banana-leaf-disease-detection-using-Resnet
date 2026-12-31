# AgriVision AI — Open-Set Banana Leaf Disease Recognition

## Quick Start

1. **Run Training & Comparative Evaluation (GPU CUDA):**
   ```powershell
   $env:PYTHONPATH="r:\TARP"
   R:\TARP\.venv\Scripts\python.exe r:\TARP\src\train_and_eval.py
   ```
2. **Generate Research Figures:**
   ```powershell
   $env:PYTHONPATH="r:\TARP"
   R:\TARP\.venv\Scripts\python.exe r:\TARP\src\generate_figures.py
   ```
3. **Launch AgriVision AI Web Application:**
   ```powershell
   $env:PYTHONPATH="r:\TARP"
   R:\TARP\.venv\Scripts\uvicorn.exe app.main:app --host 127.0.0.1 --port 8000
   ```
   Open `http://127.0.0.1:8000` in your browser.

