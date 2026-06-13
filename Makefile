PYTHON ?= python
VENV := .venv
PY := $(VENV)/Scripts/python
PIP := $(PY) -m pip
STREAMLIT := $(VENV)/Scripts/streamlit

.PHONY: venv install install-gpu check-gpu run clean

venv:
	$(PYTHON) -m venv $(VENV)
	$(PIP) install --upgrade pip

install: venv
	$(PIP) install -r requirements.txt

install-gpu: venv
	$(PIP) uninstall -y torch torchvision torchaudio
	$(PIP) install torch torchvision torchaudio --index-url https://download.pytorch.org/whl/cu128
	$(PIP) install -r requirements.txt

check-gpu:
	$(PY) -c "import torch; print('torch:', torch.__version__); print('cuda available:', torch.cuda.is_available()); print('cuda runtime:', torch.version.cuda); print('device:', torch.cuda.get_device_name(0) if torch.cuda.is_available() else 'CPU')"

run:
	$(STREAMLIT) run app.py

clean:
	if exist $(VENV) rmdir /s /q $(VENV)
