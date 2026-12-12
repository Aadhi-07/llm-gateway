PYTEST ?= .venv/bin/pytest
BASE_URL ?= http://127.0.0.1:8000

.PHONY: up down logs test smoke

up:
	docker compose up -d --build

down:
	docker compose down

logs:
	docker compose logs -f

test:
	$(PYTEST) -v

smoke:
	@echo "Checking health at $(BASE_URL)/health..."
	@curl -fsS "$(BASE_URL)/health" && echo ""
	@echo "Checking chat completion at $(BASE_URL)/v1/chat/completions..."
	@if [ -n "$$GATEWAY_API_KEY" ]; then \
		curl -fsS "$(BASE_URL)/v1/chat/completions" \
			-H "Content-Type: application/json" \
			-H "Authorization: Bearer $$GATEWAY_API_KEY" \
			-d '{"messages":[{"role":"user","content":"Say ok in one word."}]}' && echo ""; \
	else \
		curl -fsS "$(BASE_URL)/v1/chat/completions" \
			-H "Content-Type: application/json" \
			-d '{"messages":[{"role":"user","content":"Say ok in one word."}]}' && echo ""; \
	fi
