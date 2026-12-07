# DeepHoard shortcuts. `make` lists the targets.
#
#   make setup models                                  # once
#   make search Q=Иванов PAGES=~/films/004001234/frames
#   make search QUERIES=my_surnames.txt PAGES=<panels> BOXES=<boxes.jsonl> NAME="My film"
#
# Any other search option goes through ARGS, e.g. ARGS="--alt-margin 3 --tag conservative".
# On Linux with an NVIDIA card set TORCH_INDEX to the PyTorch CUDA wheel index (e.g. https://download.pytorch.org/whl/cu128).

PYTHON_VERSION ?= 3.12
TORCH_INDEX    ?=
HTR    := .venv-htr/bin/python
RFDETR := .venv-rfdetr/bin/python
RUN    := $(HTR) -X utf8 -m deephoard
UV     := $(shell command -v uv 2>/dev/null)

# search inputs
Q        ?=
QUERIES  ?=
PAGES    ?=
BOXES    ?=
NAME     ?=
ARGS     ?=
LEVEL    ?=

# zsh leaves ~ in PAGES=~/... unexpanded
home = $(patsubst ~%,$(HOME)%,$1)
SEARCH_ARGS = $(foreach s,$(Q),--q $(s)) $(if $(QUERIES),--queries "$(call home,$(QUERIES))") --pages "$(call home,$(PAGES))" \
              --name "$$name" $(if $(BOXES),--boxes "$(call home,$(BOXES))",--segmenter rfdetr) $(ARGS)

.DEFAULT_GOAL := help
.PHONY: help setup models device search report scan scan-list panel power mcp

help: ## list the targets
	@grep -E '^[a-z-]+:.*## ' $(MAKEFILE_LIST) | awk -F':.*## ' '{printf "  make %-10s %s\n", $$1, $$2}'

# venv + install; uv when present (much faster), else venv + pip. $1 venv, $2 requirements file
define make_venv
	test -x $1/bin/python || $(if $(UV),uv venv -q -p $(PYTHON_VERSION) $1,python$(PYTHON_VERSION) -m venv $1)
	$(if $(TORCH_INDEX),$(if $(UV),uv pip install -p $1/bin/python,$1/bin/python -m pip install) torch==2.11.0 torchvision==0.26.0 --index-url $(TORCH_INDEX))
	$(if $(UV),uv pip install -p $1/bin/python,$1/bin/python -m pip install) -r $2
	touch $1/.installed
endef

.venv-htr/.installed: requirements.txt
	$(call make_venv,.venv-htr,requirements.txt)

.venv-rfdetr/.installed: requirements-rfdetr.txt
	$(call make_venv,.venv-rfdetr,requirements-rfdetr.txt)

setup: .venv-htr/.installed .venv-rfdetr/.installed ## create both Python environments

models: .venv-htr/.installed ## download the CTC reader and RF-DETR; e10 comes with the app (start.sh --install)
	$(HTR) -c "import shutil, pathlib; from huggingface_hub import hf_hub_download as d; \
	p = pathlib.Path('models/crnn_ctc_russian'); p.mkdir(parents=True, exist_ok=True); \
	shutil.copyfile(d('achimrabus/crnn-ctc-russian', 'best_model.pt'), p / 'best_model.pt'); \
	print(d('Kansallisarkisto/rfdetr-textline-textregion-detection-2xl', 'checkpoint_best_total.pth'))"
	@test -f models/e10/model.safetensors || echo "models/e10/ missing: run ./start.sh --install, it downloads e10 from the models-v1 release and checks it"

device: ## show the compute device the search will use
	@$(HTR) -c "from deephoard.device import DEVICE; print(DEVICE)"

search: ## search PAGES for Q=<surname> (space-separated) or QUERIES=<file>; NAME=<film> (default: folder above frames/); BOXES=<jsonl> skips line detection
	@test -n "$(PAGES)" || { echo "set PAGES=<folder of frames (or panels with BOXES)>"; exit 1; }
	@test -n "$(Q)$(QUERIES)" || { echo "set Q=<surname> or QUERIES=<file>"; exit 1; }
	@p="$(call home,$(PAGES))"; p="$${p%/}"; p="$${p%/frames}"; name="$(NAME)"; name="$${name:-$${p##*/}}"; \
	$(RUN).search $(SEARCH_ARGS)

report: ## rebuild the reports of a finished search (same Q/QUERIES/PAGES/NAME)
	$(MAKE) search ARGS="--report-only $(ARGS)"

scan: ## scan the whole library (DEEPHOARD_LIBRARY), film after film
	$(RUN).scan_all $(ARGS)

scan-list: ## show what the library scan has done and what waits
	$(RUN).scan_all --list

panel: ## progress panel with power regulator at http://localhost:8768/
	$(RUN).scan_panel $(ARGS)

power: ## show the power level of a running scan, or set it: LEVEL=pause|low|half|max
	$(RUN).power $(LEVEL)

mcp: ## run the app without a window, agent access on; prints the MCP address (Ctrl+C stops)
	python3 start.py --no-browser --mcp $(ARGS)
