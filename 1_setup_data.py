"""1_setup_data.py — Descarga los datos del proyecto desde Google Drive y los deja en ./data/.

El archivo publicado contiene solo rasgos numéricos y etiquetas derivados de DAiSEE (sin imágenes ni
videos, conforme a su licencia): daisee_preparado.csv, preprocesamiento.json, secuencias.npz y
ventanas_prueba.csv.

Uso:  python 1_setup_data.py
"""
import sys
import zipfile
from pathlib import Path

import gdown

ID_DRIVE = "1Bvj6t4In1CzyHnBKW-5s1SuScINzL3V1" 
BASE = Path(__file__).resolve().parent
DATA = BASE / "data"
ESPERADOS = ["daisee_preparado.csv", "preprocesamiento.json", "secuencias.npz", "ventanas_prueba.csv"]


def main():
    DATA.mkdir(exist_ok=True)
    if all((DATA / f).exists() for f in ESPERADOS):
        print("Los datos ya están en ./data; no se descarga de nuevo.")
        return
    destino = DATA / "daisee_rasgos.zip"
    print("Descargando datos desde Google Drive...")
    ruta = gdown.download(id=ID_DRIVE, output=str(destino), quiet=False)
    if ruta is None or not destino.exists():
        sys.exit("No se pudo descargar. Verifique que el archivo esté compartido como "
                 "'Cualquier persona con el enlace' y el ID en ID_DRIVE.")
    with zipfile.ZipFile(destino) as z:
        z.extractall(DATA)
    destino.unlink()
    faltan = [f for f in ESPERADOS if not (DATA / f).exists()]
    if faltan:
        sys.exit(f"Faltan archivos tras descomprimir: {faltan}")
    tam = sum((DATA / f).stat().st_size for f in ESPERADOS) / 2**20
    print(f"Listo: {len(ESPERADOS)} archivos en ./data ({tam:.1f} MiB).")


if __name__ == "__main__":
    main()
