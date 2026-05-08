install:
	pip install -r requirements.txt

# Phase 1
chat:
	python src/chat.py

# Phase 2
ingest:
	python src/ingest.py

ask:
	python src/rag.py "$(Q)"

# Phase 3
serve:
	uvicorn src.api:app --reload --port 8000

.PHONY: install chat ingest ask serve
