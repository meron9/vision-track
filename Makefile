# Активирует venv автоматически для всех команд
export PATH := $(CURDIR)/venv/Scripts:$(CURDIR)/venv/bin:$(PATH)

# CUDA wheel URL — cu124 совместим с CUDA 12.x (11.x тоже работает)
TORCH_INDEX := https://download.pytorch.org/whl/cu124

all: venv setup run

venv:
	python -m venv venv

setup:
	python -m pip install --upgrade pip
	pip install torch torchvision --index-url $(TORCH_INDEX)
	pip install -r requirements.txt

run:
	streamlit run app.py