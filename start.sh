#!/bin/bash
# start.sh - Jalankan backend VTO Nayowa

set -e

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
PROJECT_DIR="$(dirname "$SCRIPT_DIR")"

echo "═══════════════════════════════════════════════════"
echo "  🦅  Nayowa VTO Backend — DensePose"
echo "═══════════════════════════════════════════════════"
echo "Backend dir : $SCRIPT_DIR"
echo ""

# Aktifkan virtual environment (cek di folder backend dulu, lalu parent)
if [ -f "$SCRIPT_DIR/venv/bin/activate" ]; then
    echo "→ Mengaktifkan virtual environment (backend/venv)..."
    source "$SCRIPT_DIR/venv/bin/activate"
elif [ -f "$PROJECT_DIR/venv/bin/activate" ]; then
    echo "→ Mengaktifkan virtual environment (../venv)..."
    source "$PROJECT_DIR/venv/bin/activate"
else
    echo "⚠ venv tidak ditemukan, menggunakan Python sistem"
fi

echo "→ Menjalankan server di http://localhost:8000"
echo ""

cd "$SCRIPT_DIR"
python server.py
