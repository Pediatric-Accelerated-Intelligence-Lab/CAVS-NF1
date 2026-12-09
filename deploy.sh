#!/usr/bin/env bash
set -e

source .cavs/bin/activate

temp_parent=$(.cavs/bin/python -c 'from pathlib import Path; from tempfile import gettempdir; print(Path(gettempdir()).resolve())')
CAVS_NF1_UPLOAD_TMP="$temp_parent/cavs-nf1-uploads-$(id -u)"
(umask 077; mkdir -p "$CAVS_NF1_UPLOAD_TMP")
if [[ -L "$CAVS_NF1_UPLOAD_TMP" || ! -O "$CAVS_NF1_UPLOAD_TMP" ]]; then
    echo "CAVS-NF1 needs a private, user-owned upload temp directory." >&2
    exit 1
fi
chmod 700 "$CAVS_NF1_UPLOAD_TMP"
export CAVS_NF1_UPLOAD_TMP
# Gradio's finished uploads and downloads keep their existing cache location.
export GRADIO_TEMP_DIR="${GRADIO_TEMP_DIR:-$temp_parent/gradio}"
export TMPDIR="$CAVS_NF1_UPLOAD_TMP"

exec .cavs/bin/python app_nf1.py
