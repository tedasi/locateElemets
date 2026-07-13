#!/usr/bin/env bash
# ============================================================
# Fase 0 - Script de instalación del entorno
# Proyecto: Identificación y Seguimiento de Elementos Ferroviarios
# Modelo: nvidia/LocateAnything-3B
# ============================================================
set -e

ENV_NAME="locate_anything_rail"
PYTHON_VERSION="3.10"

echo ">> [1/6] Verificando GPU NVIDIA disponible..."
if ! command -v nvidia-smi &> /dev/null; then
    echo "ERROR: nvidia-smi no encontrado. Se requiere GPU NVIDIA (Ampere/Hopper/Lovelace/Blackwell)."
    echo "Arquitecturas soportadas oficialmente: A100 (Ampere), H100 (Hopper), L40/RTX4090 (Lovelace), Blackwell."
    exit 1
fi
nvidia-smi --query-gpu=name,memory.total,driver_version --format=csv

echo ">> [2/6] Verificando SO..."
if [[ "$(uname)" != "Linux" ]]; then
    echo "AVISO: el model card solo garantiza soporte oficial en Linux. Windows/macOS no están soportados."
fi

echo ">> [3/6] Creando entorno conda '$ENV_NAME' con Python $PYTHON_VERSION..."
conda create -y -n "$ENV_NAME" python="$PYTHON_VERSION"
# Alternativa sin conda:
# python3.10 -m venv .venv && source .venv/bin/activate

echo ">> [4/6] Activando entorno..."
source activate "$ENV_NAME" 2>/dev/null || conda activate "$ENV_NAME"

echo ">> [5/6] Instalando PyTorch (ajustar versión CUDA según tu driver)..."
echo "   Comprueba tu versión de CUDA con: nvidia-smi (columna 'CUDA Version')"
pip install torch --index-url https://download.pytorch.org/whl/cu121

echo ">> [6/6] Instalando dependencias del proyecto (requirements.txt)..."
pip install -r requirements.txt

echo ""
echo "Instalación base completada."
echo "Siguiente paso: ejecutar 'python src/check_environment.py' para validar GPU, CUDA y descarga del modelo."