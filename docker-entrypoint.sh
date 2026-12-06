#!/bin/sh
# DeepHoard in a container (see Dockerfile).
#   (nothing)        the program with its page, on port 8770
#   install          install the environments and the models, then exit
#   search <args>    the search itself, without the page: python -m deephoard.search <args>
set -e
mkdir -p /deephoard/home
cp -a /opt/deephoard/. /deephoard/      # the code of this image; environments, models and results stay as they are
cd /deephoard
# no NVIDIA card passed into the container: the processor (slow, but it works everywhere)
if [ -z "${DEEPHOARD_DEVICE:-}" ] && ! command -v nvidia-smi >/dev/null 2>&1; then
    export DEEPHOARD_DEVICE=cpu
fi
case "${1:-}" in
    install)
        exec ./start.sh --install ;;
    search)
        shift
        if [ ! -f .venv-htr/.installed ] || [ ! -f .venv-rfdetr/.installed ] || [ ! -f models/e10/model.safetensors ]; then
            ./start.sh --install
        fi
        exec .venv-htr/bin/python -X utf8 -m deephoard.search "$@" ;;
    *)
        exec ./start.sh "$@" ;;
esac
