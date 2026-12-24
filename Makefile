# The default target never starts inference, downloads data, or needs an accelerator.
PYTHON ?= python3
JOBS ?= 4
export PYTHONPATH := .
export OMP_NUM_THREADS := 2
export MKL_NUM_THREADS := 1
export OPENBLAS_NUM_THREADS := 1
export SOURCE_DATE_EPOCH := 1798070400
export FORCE_SOURCE_DATE := 1
export TZ := UTC
export MPLBACKEND := Agg

.PHONY: help native test test-models audit verify analysis figures paper preview reproduce release demo records

help:
	@printf '%s\n' 'make records      fetch and verify the release data for a source checkout' \
	'make verify       check the compact records and manuscript quantities' \
	'make reproduce    re-estimate tables and figures on CPU and build the PDF' \
	'make paper        build from the supplied figure and table files' \
	'make demo         run a complete exchange with no model weights' \
	'make test         build native kernels and run the model-free tests' \
	'make test-models  include synthetic model and cache tests' \
	'make audit        rerun exact enumeration and serialized trials'

native:
	bash native/build.sh

demo:
	$(PYTHON) scripts/demo.py

test: native
	$(PYTHON) -m pytest -q --ignore=tests/test_live.py --ignore=tests/test_joint.py

test-models: native
	$(PYTHON) -m pytest -q

audit: native
	mkdir -p tmp/audit
	$(PYTHON) scripts/exact_audit.py --output tmp/audit/exact.json
	$(PYTHON) scripts/round_audit.py --output tmp/audit/iterations.json
	$(PYTHON) scripts/tree_audit.py --output tmp/audit/tree.json
	$(PYTHON) scripts/validate_wire.py --workers $(JOBS) --output tmp/audit/wire.json
	$(PYTHON) scripts/validate_wire.py --workers $(JOBS) --joint --output tmp/audit/joint.json
	for name in exact iterations tree wire joint; do cmp "results/audit/$$name.json" "tmp/audit/$$name.json" || exit 1; done

records:
	$(PYTHON) scripts/records.py

verify:
	$(PYTHON) scripts/verify.py

analysis:
	$(PYTHON) scripts/analyze.py
	$(PYTHON) scripts/feedback_summary.py
	$(PYTHON) scripts/live_summary.py

figures:
	$(PYTHON) scripts/tables.py
	$(PYTHON) scripts/figures.py

paper:
	mkdir -p paper/.build artifacts
	cd paper && TEXINPUTS=./iclr: latexmk -pdf -interaction=nonstopmode -halt-on-error -outdir=.build paper.tex
	$(PYTHON) scripts/check_tex.py paper
	cp paper/.build/paper.pdf artifacts/paper.pdf

preview:
	mkdir -p paper/.build artifacts
	cd paper && TEXINPUTS=./iclr: latexmk -pdf -interaction=nonstopmode -halt-on-error -outdir=.build iclr-preview.tex
	$(PYTHON) scripts/check_tex.py iclr-preview
	cp paper/.build/iclr-preview.pdf artifacts/iclr-preview.pdf

reproduce:
	$(MAKE) analysis
	$(MAKE) figures
	$(MAKE) verify
	$(MAKE) paper

release:
	$(MAKE) verify
	$(MAKE) paper
	$(MAKE) preview
	$(PYTHON) scripts/bundle.py
