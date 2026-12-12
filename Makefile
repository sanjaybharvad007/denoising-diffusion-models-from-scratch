.PHONY: help install test lint train analyze report all viewer viewer-test clean

help:
	@echo "make install      install Python dependencies"
	@echo "make test         run the Python test suite"
	@echo "make lint         pyflakes over the package and tests"
	@echo "make train        train all 39 runs (cached)"
	@echo "make analyze      run the eleven experiments over the trained runs"
	@echo "make report       regenerate figures, tables and viewer data"
	@echo "make all          train + analyze + report"
	@echo "make viewer       build the denoising viewer and serve it on :8000"
	@echo "make viewer-test  type-check and test the viewer"

install:
	pip install -r requirements.txt

test:
	python -m pytest -q

lint:
	python -m pyflakes diffusion tests scripts

train:
	python -m diffusion train

analyze:
	python -m diffusion analyze

report:
	python -m diffusion report

all:
	python -m diffusion all

viewer:
	cd viewer && npm install && npm run data && npm run build && python -m http.server 8000

viewer-test:
	cd viewer && npm install && npm test

clean:
	rm -rf runs viewer/dist viewer/node_modules .pytest_cache
