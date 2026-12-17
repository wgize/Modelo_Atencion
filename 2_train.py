"""2_train.py — Entrena y evalúa los modelos de estimación de atención y fatiga sobre DAiSEE.

Tesis: Desarrollo de un modelo espaciotemporal de estimación de atención y fatiga estudiantil
basado en visión computacional para educación virtual (EPIIS - UNSAAC).

Modelos (los tres usan los mismos datos y particiones):
  - ALEBk (réplica): regresión logística sobre la frecuencia de parpadeo.
  - MATT  (réplica): una SVM por grupo de señales (parpadeo, pose, mirada, boca) y fusión de puntuaciones.
  - Propuesto: red temporal causal (convoluciones dilatadas + GRU) sobre los rasgos por cuadro,
    con dos salidas: atención baja y aburrimiento alto (indicador aproximado de fatiga).

Uso:   python 2_train.py            (usa ./data y escribe en ./outputs)
       python 2_train.py --cpu      (fuerza CPU)
Requiere haber ejecutado antes:  python 1_setup_data.py
"""
import argparse
import json
import os
import random
import time
from pathlib import Path

import numpy as np
import pandas as pd
from scipy import stats
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (balanced_accuracy_score, confusion_matrix, f1_score,
                             precision_score, recall_score, roc_auc_score)
from sklearn.svm import SVC

import torch
import torch.nn as nn
import torch.nn.functional as F

BASE = Path(__file__).resolve().parent
OBJETIVOS = {"atencion": "atencion_baja", "fatiga": "aburrimiento_alto"}
GRUPOS = {  # grupos de señales de MATT; se usan los rasgos seleccionados que pertenezcan a cada uno
    "parpadeo": ["ear_media", "ear_de", "ear_min", "parpadeos_min", "perclos"],
    "boca": ["mar_media", "mar_max", "bostezos"],
    "pose": ["yaw_media", "yaw_de", "pitch_media", "pitch_de", "roll_media", "roll_de", "mov_cabeza"],
    "mirada": ["mirada_h_media", "mirada_h_de", "mirada_v_media", "mirada_v_de", "prop_mirada_fuera"],
}
FPS = 15                       # cuadros analizados por segundo
VENTANA = 2 * FPS              # ventana de 2 s para la hipótesis específica 2
FINES_VENTANA = list(range(VENTANA, 10 * FPS + 1, FPS))  # fin de cada ventana: 2 s, 3 s, ..., 10 s


# ---------------------------------------------------------------------------------------------
# Utilidades
# ---------------------------------------------------------------------------------------------
def fijar_semilla(s):
    random.seed(s); np.random.seed(s); torch.manual_seed(s)
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False


def elegir_dispositivo(forzar_cpu, vram_gb):
    """Usa la GPU solo si PyTorch tiene código compilado para su arquitectura.

    Las ruedas de PyTorch para CUDA 12.8 o superior no incluyen Pascal (sm_6x), la arquitectura de la
    Quadro P2000. En ese caso se usa CPU y se avisa. El modelo es pequeño, así que la CPU es viable.
    """
    if forzar_cpu or not torch.cuda.is_available():
        return torch.device("cpu"), "CPU (sin GPU disponible o --cpu)"
    mayor, menor = torch.cuda.get_device_capability(0)
    archs = torch.cuda.get_arch_list()
    compatible = any(a.startswith("sm_") and int(a[3:]) // 10 == mayor and int(a[3:]) % 10 <= menor
                     for a in archs if a[3:].isdigit())
    nombre = torch.cuda.get_device_name(0)
    if not compatible:
        return torch.device("cpu"), (f"CPU: la GPU {nombre} (sm_{mayor}{menor}) no está en esta versión de "
                                     f"PyTorch ({', '.join(archs)}). Ver README para instalar la versión cu126.")
    total = torch.cuda.get_device_properties(0).total_memory / 2**30
    torch.cuda.set_per_process_memory_fraction(min(1.0, vram_gb / total), 0)
    return torch.device("cuda"), f"GPU {nombre} ({total:.1f} GB), límite {min(vram_gb, total):.1f} GB"


def ram_gb():
    """Memoria residente del proceso (Linux: /proc/self/status)."""
    try:
        with open("/proc/self/status") as f:
            for linea in f:
                if linea.startswith("VmRSS:"):
                    return int(linea.split()[1]) / 2**20
    except OSError:
        pass
    return 0.0


def controlar_ram(limite_gb, etapa):
    """Límite de RAM: detiene el programa si supera el tope (equipo del docente: 62 GB)."""
    uso = ram_gb()
    if uso > limite_gb:
        raise MemoryError(f"Uso de RAM {uso:.1f} GB supera el límite de {limite_gb} GB en: {etapa}")
    return uso


def metricas(y, prob, umbral):
    pred = (prob >= umbral).astype(int)
    tn, fp, fn, tp = confusion_matrix(y, pred, labels=[0, 1]).ravel()
    return {
        "exactitud": (tp + tn) / len(y),
        "exactitud_balanceada": balanced_accuracy_score(y, pred),
        "f1_macro": f1_score(y, pred, average="macro", zero_division=0),
        "precision": precision_score(y, pred, zero_division=0),
        "sensibilidad": recall_score(y, pred, zero_division=0),
        "especificidad": tn / (tn + fp) if tn + fp else np.nan,
        "auc": roc_auc_score(y, prob) if len(np.unique(y)) == 2 else np.nan,
        "umbral": umbral, "tn": int(tn), "fp": int(fp), "fn": int(fn), "tp": int(tp),
    }


def mejor_umbral(y, prob):
    """Umbral que maximiza la exactitud balanceada en validación (mismo criterio para todos los modelos)."""
    candidatos = np.unique(np.quantile(prob, np.linspace(0.01, 0.99, 197)))
    puntajes = [balanced_accuracy_score(y, (prob >= u).astype(int)) for u in candidatos]
    return float(candidatos[int(np.argmax(puntajes))])


# ---------------------------------------------------------------------------------------------
# Modelos de referencia
# ---------------------------------------------------------------------------------------------
class ALEBk:
    """Réplica de ALEBk: la atención se estima a partir de la frecuencia de parpadeo."""
    def __init__(self, rasgo):
        self.rasgo = rasgo
        self.m = LogisticRegression(class_weight="balanced")

    def fit(self, df, y):
        self.m.fit(df[[self.rasgo]].values, y); return self

    def predict_proba(self, df):
        return self.m.predict_proba(df[[self.rasgo]].values)[:, 1]


class MATT:
    """Réplica de MATT: una SVM por grupo de señales, sin memoria temporal, y fusión por promedio."""
    def __init__(self, grupos, semilla):
        self.grupos = grupos
        self.svms = {g: SVC(kernel="rbf", C=1.0, gamma="scale", class_weight="balanced",
                            probability=True, random_state=semilla) for g in grupos}

    def fit(self, df, y):
        for g, cols in self.grupos.items():
            self.svms[g].fit(df[cols].values, y)
        return self

    def predict_proba(self, df):
        return np.mean([self.svms[g].predict_proba(df[c].values)[:, 1] for g, c in self.grupos.items()], axis=0)


# ---------------------------------------------------------------------------------------------
# Modelo propuesto
# ---------------------------------------------------------------------------------------------
class BloqueCausal(nn.Module):
    """Convolución 1D dilatada y causal: la salida en t solo usa cuadros hasta t."""
    def __init__(self, canales, dilatacion, abandono):
        super().__init__()
        self.pad = 2 * dilatacion
        self.conv = nn.Conv1d(canales, canales, kernel_size=3, dilation=dilatacion)
        self.norm = nn.GroupNorm(1, canales)
        self.drop = nn.Dropout(abandono)

    def forward(self, x):                      # x: (B, C, T)
        h = self.conv(F.pad(x, (self.pad, 0)))
        return x + self.drop(F.gelu(self.norm(h)))


class ModeloTemporal(nn.Module):
    def __init__(self, n_rasgos, canales=64, abandono=0.2):
        super().__init__()
        self.entrada = nn.Conv1d(n_rasgos, canales, kernel_size=1)
        self.bloques = nn.Sequential(*[BloqueCausal(canales, d, abandono) for d in (1, 2, 4, 8)])
        self.gru = nn.GRU(canales, canales, batch_first=True)
        self.salida = nn.Linear(canales, len(OBJETIVOS))  # una salida por objetivo

    def forward(self, x):                      # x: (B, T, F) -> logits (B, T, 2)
        h = self.bloques(self.entrada(x.transpose(1, 2))).transpose(1, 2)
        h, _ = self.gru(h)
        return self.salida(h)


def logits_finales(modelo, X, largos, disp, lote=256):
    modelo.eval(); res = []
    with torch.no_grad():
        for i in range(0, len(X), lote):
            xb = torch.from_numpy(X[i:i + lote]).float().to(disp)
            out = modelo(xb).float().cpu().numpy()
            idx = np.clip(largos[i:i + lote] - 1, 0, X.shape[1] - 1)
            res.append(out[np.arange(len(out)), idx])
    return np.concatenate(res)


def entrenar_temporal(X, largos, Y, part, disp, args, registro):
    """Entrena con la partición de entrenamiento y detiene según el AUC medio de validación."""
    tr, va = np.where(part == "Train")[0], np.where(part == "Validation")[0]
    modelo = ModeloTemporal(X.shape[2]).to(disp)
    opt = torch.optim.AdamW(modelo.parameters(), lr=args.lr, weight_decay=1e-4)
    pos = Y[tr].mean(axis=0)
    peso_pos = torch.tensor((1 - pos) / np.maximum(pos, 1e-6), dtype=torch.float32, device=disp)
    usar_amp = disp.type == "cuda"
    escalador = torch.amp.GradScaler("cuda", enabled=usar_amp)
    mejor, paciencia, mejor_estado, historia = -1, 0, None, []
    t_ini = time.time()
    for ep in range(1, args.epocas + 1):
        modelo.train(); perm = np.random.permutation(tr); perdida_total = 0.0
        for i in range(0, len(perm), args.lote):
            b = perm[i:i + args.lote]
            xb = torch.from_numpy(X[b]).float().to(disp)
            yb = torch.from_numpy(Y[b]).float().to(disp)
            lb = torch.from_numpy(largos[b]).long().to(disp)
            with torch.autocast(device_type=disp.type, dtype=torch.float16, enabled=usar_amp):
                out = modelo(xb).float()
            # pérdida principal: salida en el último cuadro real de cada clip
            final = out[torch.arange(len(b), device=disp), (lb - 1).clamp(min=0)]
            perdida = F.binary_cross_entropy_with_logits(final, yb, pos_weight=peso_pos)
            # pérdida auxiliar: salidas al final de cada ventana, para que las estimaciones intermedias
            # (usadas en la hipótesis específica 2) también sean válidas
            fines = torch.tensor([e - 1 for e in FINES_VENTANA[:-1]], device=disp)
            validas = (fines.unsqueeze(0) < lb.unsqueeze(1)).float().unsqueeze(-1)
            inter = out[:, fines]
            aux = F.binary_cross_entropy_with_logits(inter, yb.unsqueeze(1).expand_as(inter),
                                                     pos_weight=peso_pos, reduction="none")
            perdida = perdida + 0.3 * (aux * validas).sum() / validas.sum().clamp(min=1) / len(OBJETIVOS)
            opt.zero_grad(set_to_none=True)
            escalador.scale(perdida).backward()
            escalador.unscale_(opt)
            nn.utils.clip_grad_norm_(modelo.parameters(), 1.0)
            escalador.step(opt); escalador.update()
            perdida_total += perdida.item() * len(b)
        prob_va = 1 / (1 + np.exp(-logits_finales(modelo, X[va], largos[va], disp)))
        auc_va = np.mean([roc_auc_score(Y[va, k], prob_va[:, k]) for k in range(Y.shape[1])])
        historia.append({"epoca": ep, "perdida": perdida_total / len(tr), "auc_val": auc_va})
        uso = controlar_ram(args.ram_gb, f"época {ep}")
        registro(f"  época {ep:2d}  pérdida {perdida_total / len(tr):.4f}  AUC val {auc_va:.4f}  RAM {uso:.2f} GB")
        if auc_va > mejor:
            mejor, paciencia = auc_va, 0
            mejor_estado = {k: v.detach().cpu().clone() for k, v in modelo.state_dict().items()}
        else:
            paciencia += 1
            if paciencia >= args.paciencia:
                registro(f"  parada temprana en la época {ep}")
                break
    modelo.load_state_dict(mejor_estado)
    pico = torch.cuda.max_memory_allocated() / 2**30 if disp.type == "cuda" else 0.0
    return modelo, pd.DataFrame(historia), time.time() - t_ini, pico


# ---------------------------------------------------------------------------------------------
# Pruebas de hipótesis
# ---------------------------------------------------------------------------------------------
def prueba_pareada(dif, alternativa):
    """Shapiro-Wilk sobre las diferencias; t pareada si son normales, Wilcoxon si no."""
    dif = np.asarray(dif, dtype=float)
    dif = dif[~np.isnan(dif)]
    if len(dif) < 3 or np.allclose(dif, 0):
        return {"n": len(dif), "shapiro_p": np.nan, "prueba": "insuficiente", "estadistico": np.nan, "p": np.nan}
    sw_p = stats.shapiro(dif).pvalue
    if sw_p >= 0.05:
        r = stats.ttest_1samp(dif, 0, alternative=alternativa); prueba = "t pareada"
    else:
        r = stats.wilcoxon(dif, alternative=alternativa); prueba = "Wilcoxon"
    return {"n": len(dif), "media_dif": dif.mean(), "shapiro_p": sw_p, "prueba": prueba,
            "estadistico": float(r.statistic), "p": float(r.pvalue)}


def bootstrap_sujetos(df, col_a, col_b, objetivo, umbrales, n=2000, semilla=0):
    """IC 95 % de la diferencia de exactitud balanceada, remuestreando sujetos completos."""
    rng = np.random.default_rng(semilla)
    sujetos = df["sujeto"].unique(); grupos = {s: g for s, g in df.groupby("sujeto")}
    difs = []
    for _ in range(n):
        m = pd.concat([grupos[s] for s in rng.choice(sujetos, len(sujetos), replace=True)])
        y = m[objetivo].values
        if len(np.unique(y)) < 2:
            continue
        difs.append(balanced_accuracy_score(y, (m[col_a] >= umbrales[0]).astype(int))
                    - balanced_accuracy_score(y, (m[col_b] >= umbrales[1]).astype(int)))
    return np.percentile(difs, [2.5, 97.5]).tolist()


# ---------------------------------------------------------------------------------------------
# Programa principal
# ---------------------------------------------------------------------------------------------
def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--datos", default=str(BASE / "data"))
    ap.add_argument("--salida", default=str(BASE / "outputs"))
    ap.add_argument("--epocas", type=int, default=40)
    ap.add_argument("--paciencia", type=int, default=8)
    ap.add_argument("--lote", type=int, default=64)
    ap.add_argument("--lr", type=float, default=1e-3)
    ap.add_argument("--semilla", type=int, default=42)
    ap.add_argument("--vram_gb", type=float, default=4.5, help="límite de memoria de GPU (equipo del docente: 5 GB)")
    ap.add_argument("--ram_gb", type=float, default=32.0, help="límite de RAM del proceso (equipo del docente: 62 GB)")
    ap.add_argument("--hilos", type=int, default=min(8, os.cpu_count() or 1), help="hilos de CPU")
    ap.add_argument("--cpu", action="store_true")
    args = ap.parse_args()

    datos, salida = Path(args.datos), Path(args.salida)
    salida.mkdir(parents=True, exist_ok=True)
    log = open(salida / "registro.txt", "w", encoding="utf-8")
    def registro(t):
        print(t, flush=True); log.write(t + "\n"); log.flush()

    fijar_semilla(args.semilla)
    torch.set_num_threads(args.hilos)
    disp, desc = elegir_dispositivo(args.cpu, args.vram_gb)
    registro(f"Dispositivo: {desc}")
    registro(f"PyTorch {torch.__version__} | Python {'.'.join(map(str, __import__('sys').version_info[:3]))}")

    # --- datos ---
    clips = pd.read_csv(datos / "daisee_preparado.csv", dtype={"clip_id": str, "sujeto": str})
    prep = json.load(open(datos / "preprocesamiento.json", encoding="utf-8"))
    sec = np.load(datos / "secuencias.npz", allow_pickle=False)
    vent = pd.read_csv(datos / "ventanas_prueba.csv", dtype={"clip_id": str, "sujeto": str})
    rasgos = prep["rasgos"]
    orden = pd.Series(np.arange(len(sec["clip_id"])), index=sec["clip_id"].astype(str))
    clips = clips[clips["clip_id"].isin(orden.index)].reset_index(drop=True)
    idx = orden.loc[clips["clip_id"]].values
    X, largos = sec["X"][idx].astype(np.float32), sec["largo"][idx].astype(np.int64)
    Y = clips[list(OBJETIVOS.values())].values.astype(np.float32)
    part = clips["particion"].values
    registro(f"Clips: {len(clips)} | secuencias {X.shape} | rasgos por clip: {len(rasgos)}")
    registro(f"RAM tras cargar datos: {controlar_ram(args.ram_gb, 'carga de datos'):.2f} GB (límite {args.ram_gb} GB)")
    for p in ["Train", "Validation", "Test"]:
        m = part == p
        registro(f"  {p:10s}: {m.sum():5d} clips, {clips.loc[m, 'sujeto'].nunique():3d} sujetos, "
                 f"atención baja {Y[m, 0].mean():.1%}, aburrimiento alto {Y[m, 1].mean():.1%}")

    tr, va, te = (part == "Train"), (part == "Validation"), (part == "Test")
    grupos = {g: [c for c in cols if c in rasgos] for g, cols in GRUPOS.items()}
    grupos = {g: c for g, c in grupos.items() if c}
    rasgo_parp = "parpadeos_min" if "parpadeos_min" in rasgos else grupos.get("parpadeo", rasgos)[0]
    registro(f"Grupos de MATT: { {g: len(c) for g, c in grupos.items()} } | rasgo de ALEBk: {rasgo_parp}")

    pred = clips.loc[te, ["clip_id", "sujeto"] + list(OBJETIVOS.values())].reset_index(drop=True)
    filas, umbrales, tiempos = [], {}, {}

    # --- modelos de referencia (uno por objetivo) ---
    for nombre_obj, col in OBJETIVOS.items():
        y_tr, y_va = clips.loc[tr, col].values, clips.loc[va, col].values
        for nombre, modelo in [("ALEBk", ALEBk(rasgo_parp)), ("MATT", MATT(grupos, args.semilla))]:
            t0 = time.time(); modelo.fit(clips.loc[tr], y_tr); t_fit = time.time() - t0
            u = mejor_umbral(y_va, modelo.predict_proba(clips.loc[va]))
            t0 = time.time(); p_te = modelo.predict_proba(clips.loc[te]); t_inf = time.time() - t0
            pred[f"{nombre}_{nombre_obj}"] = p_te
            umbrales[f"{nombre}_{nombre_obj}"] = u
            tiempos[f"{nombre}_{nombre_obj}"] = {"entrenamiento_s": t_fit, "ms_por_clip": 1000 * t_inf / te.sum()}
            filas.append({"modelo": nombre, "objetivo": nombre_obj, **metricas(pred[col].values, p_te, u)})
            registro(f"{nombre:9s} {nombre_obj:8s} exactitud balanceada {filas[-1]['exactitud_balanceada']:.3f}  "
                     f"F1 macro {filas[-1]['f1_macro']:.3f}  AUC {filas[-1]['auc']:.3f}")
            if nombre == "MATT" and nombre_obj == "atencion":
                matt_atencion = modelo
            if nombre == "MATT" and nombre_obj == "fatiga":
                matt_fatiga = modelo

    # --- modelo propuesto (multitarea) ---
    registro("Entrenando el modelo temporal propuesto...")
    modelo, historia, t_fit, pico = entrenar_temporal(X, largos, Y, part, disp, args, registro)
    historia.to_csv(salida / "historia_entrenamiento.csv", index=False)
    torch.save(modelo.state_dict(), salida / "modelo_temporal.pt")
    prob_va = 1 / (1 + np.exp(-logits_finales(modelo, X[va], largos[va], disp)))
    if disp.type == "cuda":
        torch.cuda.synchronize()
    t0 = time.time()
    prob_te = 1 / (1 + np.exp(-logits_finales(modelo, X[te], largos[te], disp)))
    if disp.type == "cuda":
        torch.cuda.synchronize()
    t_inf = time.time() - t0
    for k, (nombre_obj, col) in enumerate(OBJETIVOS.items()):
        u = mejor_umbral(clips.loc[va, col].values, prob_va[:, k])
        pred[f"Propuesto_{nombre_obj}"] = prob_te[:, k]
        umbrales[f"Propuesto_{nombre_obj}"] = u
        filas.append({"modelo": "Propuesto", "objetivo": nombre_obj, **metricas(pred[col].values, prob_te[:, k], u)})
        registro(f"Propuesto {nombre_obj:8s} exactitud balanceada {filas[-1]['exactitud_balanceada']:.3f}  "
                 f"F1 macro {filas[-1]['f1_macro']:.3f}  AUC {filas[-1]['auc']:.3f}")
    tiempos["Propuesto"] = {"entrenamiento_s": t_fit, "ms_por_clip": 1000 * t_inf / te.sum(),
                            "ms_por_cuadro": 1000 * t_inf / largos[te].sum(), "vram_pico_gb": pico,
                            "parametros": int(sum(p.numel() for p in modelo.parameters()))}
    pd.DataFrame(filas).to_csv(salida / "metricas_prueba.csv", index=False)
    pred.to_csv(salida / "predicciones_prueba.csv", index=False)

    # --- HE1 y general: exactitud por sujeto, propuesto frente a MATT ---
    por_sujeto, hip = [], []
    for nombre_obj, col in OBJETIVOS.items():
        for s, g in pred.groupby("sujeto"):
            fila = {"sujeto": s, "objetivo": nombre_obj, "clips": len(g), "positivos": int(g[col].sum())}
            for m in ["ALEBk", "MATT", "Propuesto"]:
                yp = (g[f"{m}_{nombre_obj}"] >= umbrales[f"{m}_{nombre_obj}"]).astype(int)
                fila[f"exactitud_{m}"] = (yp == g[col]).mean()
                fila[f"exbal_{m}"] = balanced_accuracy_score(g[col], yp) if g[col].nunique() == 2 else np.nan
            por_sujeto.append(fila)
    por_sujeto = pd.DataFrame(por_sujeto)
    por_sujeto.to_csv(salida / "metricas_por_sujeto.csv", index=False)
    for nombre_obj, col in OBJETIVOS.items():
        ps = por_sujeto[por_sujeto["objetivo"] == nombre_obj]
        ic = bootstrap_sujetos(pred, f"Propuesto_{nombre_obj}", f"MATT_{nombre_obj}", col,
                               (umbrales[f"Propuesto_{nombre_obj}"], umbrales[f"MATT_{nombre_obj}"]))
        for metrica in ["exbal", "exactitud"]:
            r = prueba_pareada(ps[f"{metrica}_Propuesto"] - ps[f"{metrica}_MATT"], "greater")
            hip.append({"hipotesis": "HE1", "objetivo": nombre_obj,
                        "metrica": "exactitud balanceada por sujeto" if metrica == "exbal" else "exactitud por sujeto",
                        **r, "ic95_bootstrap_dif_exbal": ic if metrica == "exbal" else None})

    # --- HE2: tasa de cambios de estado entre ventanas consecutivas de 2 s ---
    vent = vent[vent["clip_id"].isin(pred["clip_id"])].copy()
    pos_te = {c: i for i, c in enumerate(clips.loc[te, "clip_id"])}
    Xte, lte = X[te], largos[te]
    modelo.eval()
    with torch.no_grad():
        logits_te = np.concatenate([modelo(torch.from_numpy(Xte[i:i + 256]).float().to(disp)).float().cpu().numpy()
                                    for i in range(0, len(Xte), 256)])
    for nombre_obj, col in OBJETIVOS.items():
        k = list(OBJETIVOS).index(nombre_obj)
        matt = matt_atencion if nombre_obj == "atencion" else matt_fatiga
        vent[f"MATT_{nombre_obj}"] = (matt.predict_proba(vent) >= umbrales[f"MATT_{nombre_obj}"]).astype(int)
        u = umbrales[f"Propuesto_{nombre_obj}"]
        vent[f"Propuesto_{nombre_obj}"] = [
            int(1 / (1 + np.exp(-logits_te[pos_te[c], min(f, lte[pos_te[c]]) - 1, k])) >= u)
            for c, f in zip(vent["clip_id"], vent["fin_cuadro"])]
    tasas = []
    for c, g in vent.sort_values("fin_cuadro").groupby("clip_id"):
        if len(g) < 2:
            continue
        fila = {"clip_id": c, "sujeto": g["sujeto"].iat[0]}
        for nombre_obj in OBJETIVOS:
            for m in ["MATT", "Propuesto"]:
                v = g[f"{m}_{nombre_obj}"].values
                fila[f"tau_{m}_{nombre_obj}"] = np.mean(v[1:] != v[:-1])
        tasas.append(fila)
    tasas = pd.DataFrame(tasas)
    tau_suj = tasas.groupby("sujeto").mean(numeric_only=True).reset_index()
    tau_suj.to_csv(salida / "tasa_cambios_por_sujeto.csv", index=False)
    for nombre_obj in OBJETIVOS:
        r = prueba_pareada(tau_suj[f"tau_Propuesto_{nombre_obj}"] - tau_suj[f"tau_MATT_{nombre_obj}"], "less")
        hip.append({"hipotesis": "HE2", "objetivo": nombre_obj, "metrica": "tasa de cambios por sujeto",
                    "tau_MATT": tau_suj[f"tau_MATT_{nombre_obj}"].mean(),
                    "tau_Propuesto": tau_suj[f"tau_Propuesto_{nombre_obj}"].mean(), **r})
    hip = pd.DataFrame(hip)
    hip.to_csv(salida / "pruebas_hipotesis.csv", index=False)
    json.dump({"dispositivo": desc, "umbrales": umbrales, "tiempos": tiempos, "args": vars(args)},
              open(salida / "resumen.json", "w", encoding="utf-8"), indent=2, ensure_ascii=False, default=float)
    registro("\nPruebas de hipótesis:")
    registro(hip.drop(columns=["ic95_bootstrap_dif_exbal"], errors="ignore").round(4).to_string(index=False))
    registro(f"\nRAM máxima observada: {ram_gb():.2f} GB")
    registro(f"Resultados guardados en {salida}")


if __name__ == "__main__":
    main()
