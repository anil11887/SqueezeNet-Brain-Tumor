# SqueezeNet Brain Tumor Classification

Task Sheet 1 scaffold. Model, dataset and training code are intentionally pending.

## Windows PowerShell setup

```powershell
python -m venv .venv
.\.venv\Scripts\Activate.ps1
python -m pip install --upgrade pip
python -m pip install torch torchvision --index-url https://download.pytorch.org/whl/cpu
python -m pip install -r requirements.txt
python -c "import torch, torchvision, pytest; print(torch.__version__); print(torch.rand(2, 3))"
python -m pytest --version
git init
git branch -M main
git add .
git commit -m "chore: initialize SqueezeNet project"
```

Empty data, checkpoints and results directories are included in the ZIP but ignored by Git. No tests are implemented yet.
