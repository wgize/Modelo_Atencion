# Modelo espaciotemporal de estimación de atención y fatiga estudiantil

**Tesis:** Desarrollo de un modelo espaciotemporal de estimación de atención y fatiga estudiantil basado en visión computacional para educación virtual.
**Autor:** Wendel Yovan Niño de Guzman Conde. Escuela Profesional de Ingeniería Informática y de Sistemas, UNSAAC.
**Asesor:** M.Sc. Raul Huillca Huallparimachi.

## Qué hace
Compara tres modelos con los mismos datos y las mismas particiones de DAiSEE:

| Modelo | Descripción |
|---|---|
| ALEBk (réplica) | Regresión logística sobre la frecuencia de parpadeo |
| MATT (réplica) | Una SVM por grupo de señales (parpadeo, pose, mirada) y el promedio de sus puntuaciones |
| Propuesto | Red espaciotemporal causal: 19 rasgos por cuadro, convoluciones dilatadas (d = 1, 2, 4, 8) y una GRU de 64 unidades |

Hay dos objetivos de clasificación:
- **Atención baja:** compromiso de nivel 0 o 1.
- **Aburrimiento alto:** aburrimiento de nivel 2 o 3, usado como indicador aproximado de fatiga.

La evaluación se hace en la partición de prueba, con sujetos que el modelo no vio. Se reportan la exactitud balanceada, el F1 macro, el AUC, la tasa de cambios de estado y las pruebas de hipótesis HE1 y HE2 de la tesis.

## Estructura
```
1_setup_data.py              descarga los rasgos numéricos desde Google Drive a ./data
2_train.py                   entrena ALEBk, MATT y el modelo propuesto; evalúa y escribe ./outputs
requirements.txt             dependencias (Python 3.12)
experimentos/
  evaluar_local.py           validación cruzada por sujeto (5 pliegues) sobre Train + Validation
  comparar_variantes.py      comparación de variantes del modelo en Validation
  local/resumen_cv.csv       registro de todas las variantes evaluadas con validación cruzada
  variantes_validacion/      resultados por semilla de la comparación de variantes
resultados_referencia/       salida de 2_train.py en una GTX 1050 (métricas, pruebas, modelo .pt)
```

## Datos
`1_setup_data.py` descarga de Google Drive un zip con **rasgos numéricos y etiquetas**, sin imágenes ni videos. La licencia de DAiSEE prohíbe redistribuir los videos. Para obtenerlos hay que solicitarlos a sus autores en https://people.iith.ac.in/vineethnb/resources/daisee/. Los rasgos se extrajeron con MediaPipe Face Landmarker en Google Colab.

Archivos que quedan en `./data`: `daisee_preparado.csv`, `preprocesamiento.json`, `secuencias.npz` y `ventanas_prueba.csv`.

## Instalación y ejecución local
Requisitos: Python 3.12. La GPU es opcional; sin ella el script usa la CPU.

Linux o macOS:
```bash
python3 -m venv .venv
source .venv/bin/activate
pip install --upgrade pip
pip install -r requirements.txt
python 1_setup_data.py
python 2_train.py
```

Windows (PowerShell):
```powershell
py -3.12 -m venv .venv
.venv\Scripts\Activate.ps1
pip install --upgrade pip
pip install -r requirements.txt
python 1_setup_data.py
python 2_train.py
```

`requirements.txt` instala PyTorch 2.8 para CUDA 12.6. Es la última versión que incluye la arquitectura Pascal (GTX 10xx, Quadro P2000). Si la GPU no es compatible, el script usa la CPU y lo anota en `outputs/registro.txt`.

Opciones de `2_train.py`:

| Opción | Efecto |
|---|---|
| `--cpu` | Fuerza el uso de la CPU |
| `--vram_gb 4.5` | Límite de memoria de GPU |
| `--ram_gb 32` | Límite de RAM del proceso |
| `--hilos 8` | Hilos de CPU |
| `--epocas 40` | Número máximo de épocas |
| `--semilla 42` | Semilla aleatoria |

El tiempo de ejecución es de unos 3 minutos en una GPU T4 y de unos 5 minutos en una GTX 1050.

Validación cruzada de variantes (no usa la partición de prueba):
```bash
python experimentos/evaluar_local.py --listar
python experimentos/evaluar_local.py --variantes v8_fusion
```

## Salidas (`./outputs/`)
| Archivo | Contenido |
|---|---|
| `registro.txt` | Dispositivo usado, avance del entrenamiento y resumen |
| `metricas_prueba.csv` | Métricas de cada modelo y objetivo en la partición de prueba |
| `metricas_por_sujeto.csv` | Exactitud por sujeto, base de las pruebas pareadas |
| `pruebas_hipotesis.csv` | HE1 (exactitud frente a MATT) y HE2 (tasa de cambios de estado) |
| `predicciones_prueba.csv` | Probabilidades por clip |
| `modelo_temporal.pt`, `historia_entrenamiento.csv`, `resumen.json` | Modelo, curva de entrenamiento, umbrales y tiempos |

## Licencia de los datos
Solo se publican rasgos numéricos derivados y etiquetas. Quien use estos datos debe citar:
- Gupta, A., D'Cunha, A., Awasthi, K. y Balasubramanian, V. (2022). *DAiSEE: Towards user engagement recognition in the wild* (versión 7). arXiv. https://doi.org/10.48550/arXiv.1609.01885
- Kamath, A., Biswas, A. y Balasubramanian, V. (2016). A crowdsourced approach to student engagement recognition in e-learning environments. En *2016 IEEE Winter Conference on Applications of Computer Vision (WACV)* (pp. 1–9). IEEE. https://doi.org/10.1109/WACV.2016.7477618
