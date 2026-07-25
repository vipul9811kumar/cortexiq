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

# CortexIQ Enterprise build (src/cortexiq) — Phase 0+
serve-enterprise:
	uvicorn src.cortexiq.app:app --reload --port 8100

serve-enterprise-docker:
	docker compose -f docker-compose.enterprise.yml up --build

helm-lint:
	helm lint deploy/helm/cortexiq
	helm template cortexiq deploy/helm/cortexiq >/dev/null

demo-seed:
	python scripts/seed_demo.py

demo-reset:
	rm -rf data/uploads data/audit data/feedback data/chroma
	@echo "Demo state reset — restart the server (make serve-enterprise) to pick it up clean."

test:
	pytest tests/ -v

lint:
	ruff check src/cortexiq tests

install-dev:
	pip install -r requirements-dev.txt

.PHONY: install install-dev chat ingest ask serve serve-enterprise serve-enterprise-docker helm-lint \
	demo-seed demo-reset test lint
