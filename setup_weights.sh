#!/usr/bin/env bash
# Sets up train_log/ with Practical-RIFE model weights.
#
# The model architecture file (RIFE_HDv3.py) is bundled INSIDE each
# checkpoint zip — it does NOT live in the GitHub repo itself.
# You must download it manually from the links below.

set -euo pipefail

mkdir -p train_log

echo ""
echo "========================================================"
echo "  ACTION REQUIRED: Download RIFE weights manually"
echo "========================================================"
echo ""
echo "  Recommended: v4.25.lite (fast, good quality)"
echo ""
echo "  Google Drive:"
echo "  https://drive.google.com/file/d/1zlKblGuKNatulJNFf5jdB-emp9AqGK05/view"
echo ""
echo "  Alternative: v4.25 (higher quality, slower)"
echo "  https://drive.google.com/file/d/1ZKjcbmt1hypiFprJPIKW0Tt0lr_2i7bg/view"
echo ""
echo "  After downloading, extract the zip and copy BOTH files"
echo "  into the train_log/ directory:"
echo ""
echo "    train_log/"
echo "    ├── RIFE_HDv3.py    ← model architecture (inside the zip)"
echo "    └── flownet.pkl     ← trained weights    (inside the zip)"
echo ""
echo "  Then run: pip install -r requirements.txt"
echo "  And test: python benchmark.py"
echo ""
