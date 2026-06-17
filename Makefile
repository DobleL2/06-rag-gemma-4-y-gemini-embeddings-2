.PHONY: setup ingest index retrieve eval eval-docvqa test notebooks compile clean

PYTHON := .venv/bin/python
PIP := .venv/bin/pip

setup:
	python3 -m venv .venv
	$(PIP) install --upgrade pip
	$(PIP) install -r requirements.txt

# Fase 1: descarga/parsea el subconjunto de MyFixit -> data/myfixit/records.jsonl
ingest:
	$(PYTHON) -m rag_multimodal.ingest

# Fase 2: embeddings + carga a Chroma (backend abierto por defecto, sin credenciales)
index:
	$(PYTHON) -m rag_multimodal.index

# Fase 3: demo de recuperación cross-modal (pasar --image o --text)
retrieve:
	$(PYTHON) -m rag_multimodal.retrieve --text "como retiro la bateria"

# Fase 5 - Plano 1: Recall@k / MRR en MyFixit (auto-supervisado)
eval:
	$(PYTHON) -m rag_multimodal.evaluate --plano myfixit --top-k 10

# Fase 5 - Plano 2: ANLS + Recall@k end-to-end en MP-DocVQA
eval-docvqa:
	$(PYTHON) -m rag_multimodal.evaluate --plano docvqa --top-k 5

# Tests deterministas + smoke
test:
	$(PYTHON) -m pytest -q

# Ejecuta todos los notebooks end-to-end (test de integración del material)
notebooks:
	mkdir -p outputs/notebooks
	cd notebooks && ../$(PYTHON) -m nbconvert --execute --to notebook \
		--output-dir ../outputs/notebooks --ExecutePreprocessor.timeout=600 *.ipynb

compile:
	$(PYTHON) -m compileall rag_multimodal config.py

clean:
	rm -rf __pycache__ rag_multimodal/__pycache__ tests/__pycache__ .pytest_cache
	rm -rf .ipynb_checkpoints notebooks/.ipynb_checkpoints outputs/notebooks
	rm -rf outputs/chroma/* outputs/reports/*
