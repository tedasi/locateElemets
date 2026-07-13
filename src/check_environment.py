"""
Fase 0 - Script de verificación del entorno.

Comprueba:
1. Disponibilidad de GPU NVIDIA compatible.
2. Versión de PyTorch y CUDA.
3. Descarga y carga mínima del modelo nvidia/LocateAnything-3B
   (solo tokenizer/processor, sin cargar los pesos completos, para
   verificar acceso y configuración antes de una carga completa).

Uso:
    python src/check_environment.py
"""

import sys


def check_gpu():
    import torch

    print("== PyTorch ==")
    print(f"  Versión: {torch.__version__}")
    print(f"  CUDA disponible: {torch.cuda.is_available()}")

    if not torch.cuda.is_available():
        print("  ERROR: no se detecta GPU CUDA. El modelo requiere GPU NVIDIA "
              "(Ampere/Hopper/Lovelace/Blackwell).")
        return False

    device_name = torch.cuda.get_device_name(0)
    total_mem_gb = torch.cuda.get_device_properties(0).total_memory / (1024 ** 3)
    print(f"  GPU detectada: {device_name}")
    print(f"  Memoria total: {total_mem_gb:.1f} GB")

    if total_mem_gb < 16:
        print("  AVISO: se recomienda un mínimo de 16 GB VRAM para LocateAnything-3B "
              "en modo BF16 (según pruebas de referencia del model card).")

    return True


def check_model_access(model_path: str = "nvidia/LocateAnything-3B"):
    from transformers import AutoTokenizer, AutoProcessor

    print("\n== Acceso al modelo ==")
    try:
        tokenizer = AutoTokenizer.from_pretrained(model_path, trust_remote_code=True)
        processor = AutoProcessor.from_pretrained(model_path, trust_remote_code=True)
        print(f"  OK: tokenizer y processor cargados correctamente desde '{model_path}'.")
        return True
    except Exception as exc:  # noqa: BLE001
        print(f"  ERROR al acceder al modelo: {exc}")
        print("  Verifica conexión a internet, autenticación de Hugging Face "
              "(huggingface-cli login) si el modelo requiere token, y nombre del repo.")
        return False


def main():
    ok_gpu = check_gpu()
    ok_model = check_model_access()

    print("\n== Resumen ==")
    print(f"  GPU compatible: {'SI' if ok_gpu else 'NO'}")
    print(f"  Acceso al modelo: {'SI' if ok_model else 'NO'}")

    if ok_gpu and ok_model:
        print("\nEntorno listo para la Fase 1 (extracción de fotogramas) "
              "y Fase 2 (carga completa del modelo y primera inferencia).")
        sys.exit(0)
    else:
        print("\nResuelve los errores anteriores antes de continuar.")
        sys.exit(1)


if __name__ == "__main__":
    main()
