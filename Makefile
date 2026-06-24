.PHONY: infer server test lint tidy fmt

# Run the Python inference service (terminal A)
infer:
	cd infer && uvicorn app:app --reload --port 8000

# Run the Go BFF (terminal B)
server:
	cd server && go run .

test:
	cd infer && pytest -q
	cd server && go test ./...

lint:
	cd infer && ruff check .
	cd server && go vet ./...

tidy:
	cd server && go mod tidy

fmt:
	cd infer && ruff format .
	cd server && gofmt -w .
