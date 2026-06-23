#!/bin/bash
set -e
mkdir -p data/raw/panoramic data/raw/periapical data/raw/bitewing
echo "DENTEX (MICCAI 2023): https://github.com/ibrahimethemhamamci/DENTEX"
echo "  → Place in data/raw/panoramic/"
echo "Kaggle dental-ai-dataset:"
echo "  → kaggle datasets download -d truthisneverlinear/dental-ai-dataset -p data/raw/periapical/ --unzip"
if command -v kaggle &>/dev/null; then
  kaggle datasets download -d truthisneverlinear/dental-ai-dataset -p data/raw/periapical/ --unzip
fi
