"""evaluar_local.py — Banco de pruebas local para mejorar el modelo propuesto sin gastar la partición de prueba.

Reutiliza de 2_train.py (sin modificarlo) las réplicas de ALEBk y MATT, el criterio de umbral y las pruebas
pareadas, para que lo que se mida aquí sea comparable con la entrega.

Modos
  cv (por defecto)  Validación cruzada por sujeto sobre Train + Validation (92 sujetos). La partición de
                    prueba NO se carga. Para cada variante del modelo propuesto calcula AUC, exactitud
                    balanceada y F1 macro, y una vista previa de HE1: exactitud balanceada por sujeto del
                    propuesto frente a MATT (prueba pareada unilateral), con más sujetos que en prueba (21).
                    En cada pliegue: modelos entrenados con una parte de los sujetos de entrenamiento, parada
                    temprana y umbral con el resto (igual que Train/Validation en 2_train.py).
  prueba            Entrena con Train, fija parada temprana y umbral con Validation y evalúa UNA variante en
                    Test con HE1 y HE2, como 2_train.py. Cada ejecución se anota en
                    local/registro_evaluaciones_prueba.csv.

Protocolo
  1. Probar cambios solo en modo cv y comparar en local/resumen_cv.csv.
  2. Elegir la variante con el mejor resultado en cv (decidir el criterio antes de mirar).
  3. Correr el modo prueba una vez con esa variante.
  Si se elige la variante según los resultados de prueba, los valores p de HE1 y HE2 dejan de ser válidos
  (se estaría ajustando el modelo a la muestra de prueba). Todas las evaluaciones del registro deben
  declararse en la tesis.

HE2 no se calcula en cv: requiere los rasgos de MATT por ventanas de 2 s, que solo existen para Test
(ventanas_prueba.csv).

Uso
  python experimentos/evaluar_local.py --listar
  python experimentos/evaluar_local.py                                   # todas las variantes, modo cv
  python experimentos/evaluar_local.py --variantes v3_aumento
  python experimentos/evaluar_local.py --variantes v3_aumento --set c=48 lr=5e-4 --nombre v3_c48
  python experimentos/evaluar_local.py --modo prueba --variantes v6_ensamble --confirmar
"""
import argparse
import hashlib
import importlib.util
import json
import sys
import time
from datetime import datetime
from pathlib import Path

import numpy as np
import pandas as pd
import torch
import torch.nn as nn
import torch.nn.functional as F
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import balanced_accuracy_score, f1_score, roc_auc_score
from sklearn.model_selection import StratifiedGroupKFold

RAIZ = Path(__file__).resolve().parent
PROYECTO = RAIZ.parent
spec = importlib.util.spec_from_file_location("base", PROYECTO / "2_train.py")
base = importlib.util.module_from_spec(spec)
spec.loader.exec_module(base)
OBJ = base.OBJETIVOS                       # {"atencion": "atencion_baja", "fatiga": "aburrimiento_alto"}
COLS = list(OBJ.values())
FINES_AUX = base.FINES_VENTANA[:-1]        # prefijos de 2, 3, ..., 9 s (en cuadros)

# ---------------------------------------------------------------------------------------------
# Variantes. Cada una parte de DEF; --set cambia cualquier clave sin editar el archivo.
# ---------------------------------------------------------------------------------------------
DEF = {
    "c": 32, "abandono": 0.4, "lr": 3e-4, "wd": 1e-2,   # tamaño y regularización
    "memoria": True,          # True: convoluciones causales + GRU; False: cada cuadro por separado
    "resumen": "media_de",    # "media_de": media y desviación de la secuencia; "ultimo": último cuadro
    "clip": True,             # agrega los 11 rasgos por clip (los mismos que usa MATT)
    "aux": 0.0,               # peso de la pérdida en prefijos de 2-9 s (estabiliza las salidas de HE2)
    "perdida": "bce",         # "bce" o "focal"
    "gamma": 2.0,             # parámetro de la pérdida focal
    "multitarea": True,       # True: una red con dos salidas; False: una red por objetivo
    "ensamble": 1,            # número de semillas promediadas
    "fusion": 0.0,            # peso de la regresión logística sobre los rasgos por clip en la fusión tardía
    "C_lr": 1.0,              # regularización inversa de esa regresión logística
    "norm_sujeto": False,     # rasgos relativos a la línea base de cada estudiante (sin usar etiquetas)
    "ruido": 0.0,             # desviación del ruido gaussiano en los rasgos por cuadro (entrenamiento)
    "recorte": 0.0,           # si > 0, la mitad de los clips se acortan a una fracción en [recorte, 1]
    "epocas": 40, "paciencia": 8, "lote": 64,
}
VARIANTES = {
    "v0_ultimo_cuadro": ({"resumen": "ultimo", "clip": False, "c": 64, "abandono": 0.2, "lr": 1e-3,
                          "wd": 1e-4, "aux": 0.3},
                         "Arquitectura de 2_train.py, pero con normalización por cuadro (causal)"),
    "v1_media_de_clip": ({}, "Mejor variante de comparar_variantes.py (con memoria + rasgos por clip)"),
    "v2_aux": ({"aux": 0.3}, "v1 + pérdida en prefijos"),
    "v3_aumento": ({"aux": 0.3, "ruido": 0.1, "recorte": 0.5}, "v2 + ruido y recorte temporal"),
    "v4_focal": ({"aux": 0.3, "perdida": "focal"}, "v2 con pérdida focal"),
    "v5_por_objetivo": ({"aux": 0.3, "multitarea": False}, "v2 con una red por objetivo"),
    "v6_ensamble": ({"aux": 0.3, "ruido": 0.1, "recorte": 0.5, "ensamble": 5}, "v3 promediando 5 semillas"),
    "v7_norm_sujeto": ({"aux": 0.3, "norm_sujeto": True}, "v2 con rasgos normalizados por estudiante"),
    "v8_fusion": ({"aux": 0.3, "clip": False, "fusion": 0.5},
                  "red temporal (solo cuadros) + regresión logística de rasgos por clip, promedio 50/50"),
    "v9_fusion_ens": ({"aux": 0.3, "clip": False, "fusion": 0.5, "ensamble": 3, "ruido": 0.1},
                      "v8 con 3 semillas y ruido"),
}


# ---------------------------------------------------------------------------------------------
# Modelo
# ---------------------------------------------------------------------------------------------
def resumir(h, largos):
    """Media y desviación de cada canal, solo sobre los cuadros reales (o del prefijo)."""
    m = (torch.arange(h.shape[1], device=h.device)[None] < largos[:, None]).float().unsqueeze(-1)
    n = m.sum(1).clamp(min=1)
    mu = (h * m).sum(1) / n
    de = (((h - mu.unsqueeze(1)) ** 2 * m).sum(1) / n + 1e-5).sqrt()
    return torch.cat([mu, de], 1)


class BloqueTemporal(nn.Module):
    """Convolución causal dilatada; la normalización es por cuadro para no usar instantes futuros."""
    def __init__(self, c, dilatacion, abandono):
        super().__init__()
        self.pad = 2 * dilatacion
        self.conv, self.drop = nn.Conv1d(c, c, 3, dilation=dilatacion), nn.Dropout(abandono)

    def forward(self, x):
        h = self.conv(F.pad(x, (self.pad, 0)))
        h = F.layer_norm(h.transpose(1, 2), (x.shape[1],)).transpose(1, 2)
        return x + self.drop(F.gelu(h))


class BloquePorCuadro(nn.Module):
    """Igual que BloqueTemporal, con núcleo 1: no combina cuadros distintos."""
    def __init__(self, c, abandono):
        super().__init__()
        self.conv, self.drop = nn.Conv1d(c, c, 1), nn.Dropout(abandono)

    def forward(self, x):
        h = F.layer_norm(self.conv(x).transpose(1, 2), (x.shape[1],)).transpose(1, 2)
        return x + self.drop(F.gelu(h))


class Red(nn.Module):
    def __init__(self, n_rasgos, n_clip, n_salidas, cfg):
        super().__init__()
        c, ab = cfg["c"], cfg["abandono"]
        self.entrada = nn.Conv1d(n_rasgos, c, 1)
        if cfg["memoria"]:
            self.bloques = nn.Sequential(*[BloqueTemporal(c, d, ab) for d in (1, 2, 4, 8)])
            self.gru = nn.GRU(c, c, batch_first=True)
        else:
            self.bloques = nn.Sequential(*[BloquePorCuadro(c, ab) for _ in range(4)])
            self.gru = None
        self.resumen, self.n_clip = cfg["resumen"], n_clip
        self.drop = nn.Dropout(ab)
        self.salida = nn.Linear((c if self.resumen == "ultimo" else 2 * c) + n_clip, n_salidas)

    def secuencia(self, x):                    # (B, T, F) -> (B, T, C)
        h = self.bloques(self.entrada(x.transpose(1, 2))).transpose(1, 2)
        return self.gru(h)[0] if self.gru is not None else h

    def cabeza(self, h, largos, clip):         # estimación con los cuadros 1..largo
        if self.resumen == "ultimo":
            z = h[torch.arange(len(h), device=h.device), (largos - 1).clamp(min=0)]
        else:
            z = resumir(h, largos)
        if self.n_clip:
            z = torch.cat([z, clip], 1)
        return self.salida(self.drop(z))

    def forward(self, x, largos, clip):
        return self.cabeza(self.secuencia(x), largos, clip)


def perdida(logits, y, peso, cfg):
    l = F.binary_cross_entropy_with_logits(logits, y, pos_weight=peso, reduction="none")
    if cfg["perdida"] == "focal":
        p = torch.sigmoid(logits)
        l = l * (1 - (y * p + (1 - y) * (1 - p))).pow(cfg["gamma"])
    return l


@torch.no_grad()
def predecir(modelo, d, idx, largos=None, clip=None, lote=512):
    """Probabilidades para los clips idx. largos/clip permiten estimar con un prefijo (HE2)."""
    modelo.eval()
    disp, out = d["X"].device, []
    for i in range(0, len(idx), lote):
        b = torch.as_tensor(idx[i:i + lote], device=disp)
        l = d["L"][b] if largos is None else torch.as_tensor(largos[i:i + lote], device=disp)
        c = d["C"][b] if clip is None else torch.as_tensor(clip[i:i + lote], dtype=torch.float32, device=disp)
        out.append(torch.sigmoid(modelo(d["X"][b].float(), l, c)).cpu().numpy())
    return np.concatenate(out)


def entrenar_red(cfg, d, i_tr, i_va, ks, semilla):
    """Entrena con i_tr y conserva la época con mejor AUC medio en i_va (objetivos ks)."""
    base.fijar_semilla(semilla)
    disp = d["X"].device
    modelo = Red(d["X"].shape[2], d["C"].shape[1] if cfg["clip"] else 0, len(ks), cfg).to(disp)
    opt = torch.optim.AdamW(modelo.parameters(), lr=cfg["lr"], weight_decay=cfg["wd"])
    Y = d["Y"][:, ks]
    tr = torch.as_tensor(i_tr, device=disp)
    pos = Y[tr].mean(0)
    peso = (1 - pos) / pos.clamp(min=1e-6)
    y_va = d["Ynp"][i_va][:, ks]
    fines = torch.tensor(FINES_AUX, device=disp)
    mejor, espera, estado, ep_mejor = -1.0, 0, None, 0
    for ep in range(1, cfg["epocas"] + 1):
        modelo.train()
        perm = tr[torch.randperm(len(tr), device=disp)]
        for i in range(0, len(perm), cfg["lote"]):
            b = perm[i:i + cfg["lote"]]
            x, l, y, cl = d["X"][b].float(), d["L"][b], Y[b], d["C"][b]
            if cfg["ruido"] > 0:                      # solo en cuadros con rostro; no en la columna rostro
                r = cfg["ruido"] * torch.randn_like(x) * x[..., -1:]
                r[..., -1] = 0
                x = x + r
            if cfg["recorte"] > 0:
                u = torch.empty(len(b), device=disp).uniform_(cfg["recorte"], 1.0)
                corto = torch.minimum((l.float() * u).long().clamp(min=base.VENTANA), l)
                l = torch.where(torch.rand(len(b), device=disp) < 0.5, corto, l)
            h = modelo.secuencia(x)
            loss = perdida(modelo.cabeza(h, l, cl), y, peso, cfg).mean()
            if cfg["aux"] > 0:
                val = (fines[None] < l[:, None]).float()                         # (B, prefijos)
                aux = torch.stack([perdida(modelo.cabeza(h, torch.full_like(l, e), cl), y, peso, cfg).mean(1)
                                   for e in FINES_AUX], 1)
                loss = loss + cfg["aux"] * (aux * val).sum() / val.sum().clamp(min=1)
            opt.zero_grad(set_to_none=True)
            loss.backward()
            nn.utils.clip_grad_norm_(modelo.parameters(), 1.0)
            opt.step()
        p = predecir(modelo, d, i_va)
        auc = float(np.mean([roc_auc_score(y_va[:, k], p[:, k]) for k in range(len(ks))]))
        if auc > mejor:
            mejor, espera, ep_mejor = auc, 0, ep
            estado = {k: v.detach().clone() for k, v in modelo.state_dict().items()}
        else:
            espera += 1
            if espera >= cfg["paciencia"]:
                break
    modelo.load_state_dict(estado)
    return modelo, ep_mejor


class Propuesto:
    """Una o varias redes (por objetivo y por semilla); la probabilidad final es el promedio."""
    def __init__(self, cfg, d, i_tr, i_va, semilla):
        if cfg["norm_sujeto"]:
            d = {**d, "X": d["Xs"], "C": d["Cs"]}
        self.d, self.miembros, self.epocas, self.cfg = d, [], [], cfg
        self.lr = []
        if cfg["fusion"] > 0:                  # una regresión logística por objetivo, mismos clips de entrenamiento
            Ctr = d["C"][torch.as_tensor(i_tr, device=d["C"].device)].cpu().numpy()
            for k in range(len(COLS)):
                self.lr.append(LogisticRegression(C=cfg["C_lr"], class_weight="balanced", max_iter=2000)
                               .fit(Ctr, d["Ynp"][i_tr, k]))
        for s in range(cfg["ensamble"]):
            for ks in ([[0, 1]] if cfg["multitarea"] else [[0], [1]]):
                m, ep = entrenar_red(cfg, d, i_tr, i_va, ks, semilla + 1000 * s)
                self.miembros.append((ks, m))
                self.epocas.append(ep)

    def predict(self, idx, largos=None, clip=None):
        suma, n = np.zeros((len(idx), len(COLS))), np.zeros(len(COLS))
        for ks, m in self.miembros:
            suma[:, ks] += predecir(m, self.d, idx, largos, clip)
            n[ks] += 1
        p = suma / n
        if self.lr:
            c = (self.d["C"][torch.as_tensor(idx, device=self.d["C"].device)].cpu().numpy()
                 if clip is None else np.asarray(clip, dtype=np.float32))
            w = self.cfg["fusion"]
            p = (1 - w) * p + w * np.column_stack([m.predict_proba(c)[:, 1] for m in self.lr])
        return p


# ---------------------------------------------------------------------------------------------
# Datos, referencias y evaluación
# ---------------------------------------------------------------------------------------------
def normalizar_por_sujeto(sujetos, X=None, L=None, C=None):
    """Expresa los rasgos respecto de la media y desviación de cada estudiante.

    Solo usa rasgos (nunca etiquetas). Equivale a calibrar el sistema con grabaciones del propio estudiante.
    X: cuadros (N, T, F) con la columna rostro al final; solo cuentan los cuadros reales con rostro.
    """
    Xs = None if X is None else np.zeros_like(X)
    Cs = None if C is None else np.zeros_like(C)
    for s in np.unique(sujetos):
        i = np.where(sujetos == s)[0]
        if X is not None:
            x = X[i].astype(np.float32)
            m = ((np.arange(x.shape[1])[None] < L[i][:, None]) & (x[..., -1] == 1))[..., None]
            n = max(m.sum(), 1)
            mu = (x[..., :-1] * m).sum((0, 1)) / n
            de = np.sqrt((((x[..., :-1] - mu) ** 2) * m).sum((0, 1)) / n) + 0.1
            x[..., :-1] = (x[..., :-1] - mu) / de * m
            Xs[i] = x.astype(X.dtype)
        if C is not None:
            Cs[i] = (C[i] - C[i].mean(0)) / (C[i].std(0) + 0.1)
    return Xs, Cs


def cargar(incluir_prueba, disp):
    datos = PROYECTO / "data"
    clips = pd.read_csv(datos / "daisee_preparado.csv", dtype={"clip_id": str, "sujeto": str})
    if not incluir_prueba:
        clips = clips[clips["particion"] != "Test"]
    rasgos = json.load(open(datos / "preprocesamiento.json", encoding="utf-8"))["rasgos"]
    sec = np.load(datos / "secuencias.npz", allow_pickle=False)
    orden = pd.Series(np.arange(len(sec["clip_id"])), index=sec["clip_id"].astype(str))
    clips = clips[clips["clip_id"].isin(orden.index)].reset_index(drop=True)
    idx = orden.loc[clips["clip_id"]].values
    Y = clips[COLS].values.astype(np.float32)
    X, L = np.ascontiguousarray(sec["X"][idx]), sec["largo"][idx].astype(np.int64)
    C = clips[rasgos].values.astype(np.float32)
    Xs, Cs = normalizar_por_sujeto(clips["sujeto"].values, X, L, C)
    clips_ns = clips.copy()
    clips_ns[rasgos] = Cs
    d = {"X": torch.from_numpy(X).to(disp), "L": torch.from_numpy(L).to(disp),     # X en float16
         "Y": torch.from_numpy(Y).to(disp), "C": torch.from_numpy(C).to(disp),
         "Xs": torch.from_numpy(Xs).to(disp), "Cs": torch.from_numpy(Cs).to(disp),
         "Ynp": Y, "clips_ns": clips_ns}
    return clips, rasgos, d


def ajustar_referencias(clips, rasgos, i_tr, i_va, semilla, clips_ns):
    """ALEBk y MATT por objetivo: entrenados en i_tr, umbral en i_va (igual que 2_train.py).
    MATTns: MATT con los rasgos normalizados por estudiante (control justo para norm_sujeto).
    Devuelve, por modelo, (modelo, tabla de rasgos que usa, umbral)."""
    grupos = {g: [c for c in cs if c in rasgos] for g, cs in base.GRUPOS.items()}
    grupos = {g: cs for g, cs in grupos.items() if cs}
    modelos = {}
    for obj, col in OBJ.items():
        for nombre, m, tabla in [("ALEBk", base.ALEBk("parpadeos_min"), clips),
                                 ("MATT", base.MATT(grupos, semilla), clips),
                                 ("MATTns", base.MATT(grupos, semilla), clips_ns)]:
            m.fit(tabla.iloc[i_tr], clips[col].values[i_tr])
            u = base.mejor_umbral(clips[col].values[i_va], m.predict_proba(tabla.iloc[i_va]))
            modelos[f"{nombre}_{obj}"] = (m, tabla, u)
    return modelos


def bootstrap_dif(pred, col, a, b, n=2000, semilla=0):
    """IC 95 % de la diferencia de exactitud balanceada global (a − b), remuestreando sujetos."""
    def cuentas(c):
        y, p = pred[col].values, pred[c].values
        t = pd.DataFrame({"tp": (y == 1) & (p == 1), "fn": (y == 1) & (p == 0),
                          "tn": (y == 0) & (p == 0), "fp": (y == 0) & (p == 1), "s": pred["sujeto"].values})
        return t.groupby("s").sum().values.astype(float)
    A, B = cuentas(a), cuentas(b)
    idx = np.random.default_rng(semilla).integers(0, len(A), (n, len(A)))
    with np.errstate(invalid="ignore", divide="ignore"):
        def exbal(M):
            s = M[idx].sum(1)
            return 0.5 * (s[:, 0] / (s[:, 0] + s[:, 1]) + s[:, 2] / (s[:, 2] + s[:, 3]))
        dif = exbal(A) - exbal(B)
    return np.percentile(dif[~np.isnan(dif)], [2.5, 97.5]).tolist()


def evaluar(pred):
    """pred: sujeto, objetivos, {modelo}_{obj} (probabilidad) y {modelo}_{obj}_b (decisión 0/1)."""
    modelos = [m for m in ["ALEBk", "MATT", "MATTns", "Propuesto"] if f"{m}_atencion" in pred]
    met, ps, hip = [], [], []
    for obj, col in OBJ.items():
        y = pred[col].values
        for m in modelos:
            b = pred[f"{m}_{obj}_b"].values
            sens, esp = (b[y == 1] == 1).mean(), (b[y == 0] == 0).mean()
            met.append({"modelo": m, "objetivo": obj, "auc": roc_auc_score(y, pred[f"{m}_{obj}"]),
                        "exactitud_balanceada": (sens + esp) / 2,
                        "f1_macro": f1_score(y, b, average="macro", zero_division=0),
                        "sensibilidad": sens, "especificidad": esp, "exactitud": (b == y).mean()})
        for s, g in pred.groupby("sujeto"):
            fila = {"sujeto": s, "objetivo": obj, "clips": len(g), "positivos": int(g[col].sum())}
            for m in modelos:
                fila[f"exactitud_{m}"] = (g[f"{m}_{obj}_b"] == g[col]).mean()
                fila[f"exbal_{m}"] = (balanced_accuracy_score(g[col], g[f"{m}_{obj}_b"])
                                      if g[col].nunique() == 2 else np.nan)
            ps.append(fila)
    ps = pd.DataFrame(ps)
    if "Propuesto" in modelos:
        for ref in [m for m in ["MATT", "MATTns"] if m in modelos]:
            for obj, col in OBJ.items():
                q = ps[ps["objetivo"] == obj]
                ic = bootstrap_dif(pred, col, f"Propuesto_{obj}_b", f"{ref}_{obj}_b")
                for metrica in ["exbal", "exactitud"]:
                    r = base.prueba_pareada(q[f"{metrica}_Propuesto"] - q[f"{metrica}_{ref}"], "greater")
                    hip.append({"hipotesis": "HE1" if ref == "MATT" else "HE1 (control MATTns)", "objetivo": obj,
                                "metrica": "exactitud balanceada por sujeto" if metrica == "exbal" else "exactitud por sujeto",
                                **r, "ic95_bootstrap_dif_exbal": ic if metrica == "exbal" else None})
    return pd.DataFrame(met), ps, hip


def huella(cfg):
    return hashlib.sha1(json.dumps(cfg, sort_keys=True).encode()).hexdigest()[:8]


def anexar(ruta, fila):
    df = pd.DataFrame([fila])
    if ruta.exists():                      # concat admite columnas nuevas en versiones posteriores
        df = pd.concat([pd.read_csv(ruta), df], ignore_index=True)
    df.to_csv(ruta, index=False, encoding="utf-8")


# ---------------------------------------------------------------------------------------------
# Modo cv
# ---------------------------------------------------------------------------------------------
def particiones_cv(clips, k, semilla):
    """Pliegues por sujeto, estratificados por atención baja. En cada uno, 1/5 de los sujetos de
    entrenamiento se separa para la parada temprana y el umbral."""
    y, g = clips["atencion_baja"].values, clips["sujeto"].values
    res = []
    for f, (i_tr, i_te) in enumerate(StratifiedGroupKFold(k, shuffle=True, random_state=semilla).split(clips, y, g)):
        a, b = next(StratifiedGroupKFold(5, shuffle=True, random_state=semilla + f + 1).split(i_tr, y[i_tr], g[i_tr]))
        i_fit, i_val = i_tr[a], i_tr[b]
        assert not (set(g[i_fit]) & set(g[i_val])) and not (set(g[i_tr]) & set(g[i_te])), "sujetos repetidos"
        res.append((i_fit, i_val, i_te))
    return res


def referencias_cv(clips, rasgos, pliegues, args, clips_ns):
    """ALEBk y MATT fuera de pliegue. No dependen de la variante: se guardan y se reutilizan."""
    ruta = args.salida / f"cv_referencias_k{args.pliegues}_s{args.semilla_pliegues}_m{args.semilla}.csv"
    if ruta.exists():
        r = pd.read_csv(ruta, dtype={"clip_id": str})
        if set(r["clip_id"]) == set(clips["clip_id"]) and "MATTns_atencion" in r:
            return r
    partes = []
    for f, (i_fit, i_val, i_te) in enumerate(pliegues):
        t0 = time.time()
        modelos = ajustar_referencias(clips, rasgos, i_fit, i_val, args.semilla, clips_ns)
        r = clips.iloc[i_te][["clip_id"]].copy()
        r["pliegue"] = f
        for k, (m, tabla, u) in modelos.items():
            r[k] = m.predict_proba(tabla.iloc[i_te])
            r[k + "_b"] = (r[k] >= u).astype(int)
        partes.append(r)
        print(f"  referencias, pliegue {f + 1}/{len(pliegues)} ({time.time() - t0:.0f} s)", flush=True)
    r = pd.concat(partes)
    r.to_csv(ruta, index=False)
    return r


def correr_cv(nombre, cfg, clips, d, pliegues, refs, args):
    t0, partes, epocas = time.time(), [], []
    for f, (i_fit, i_val, i_te) in enumerate(pliegues):
        prop = Propuesto(cfg, d, i_fit, i_val, args.semilla)
        p_val, p_te = prop.predict(i_val), prop.predict(i_te)
        r = clips.iloc[i_te][["clip_id"]].copy()
        for k, (obj, col) in enumerate(OBJ.items()):
            u = base.mejor_umbral(clips[col].values[i_val], p_val[:, k])
            r[f"Propuesto_{obj}"] = p_te[:, k]
            r[f"Propuesto_{obj}_b"] = (p_te[:, k] >= u).astype(int)
        partes.append(r)
        epocas += prop.epocas
        print(f"  pliegue {f + 1}/{len(pliegues)}: mejor época {prop.epocas} ({time.time() - t0:.0f} s)", flush=True)
    pred = (clips[["clip_id", "sujeto"] + COLS].merge(refs.drop(columns="pliegue"), on="clip_id")
            .merge(pd.concat(partes), on="clip_id"))
    met, ps, hip = evaluar(pred)
    carpeta = args.salida / "cv" / nombre
    carpeta.mkdir(parents=True, exist_ok=True)
    pred.to_csv(carpeta / "predicciones_oof.csv", index=False)
    met.to_csv(carpeta / "metricas.csv", index=False)
    ps.to_csv(carpeta / "metricas_por_sujeto.csv", index=False)
    pd.DataFrame(hip).to_csv(carpeta / "pruebas_hipotesis.csv", index=False)
    json.dump(cfg, open(carpeta / "config.json", "w", encoding="utf-8"), indent=2)

    fila = {"fecha": datetime.now().strftime("%Y-%m-%d %H:%M"), "variante": nombre, "huella": huella(cfg),
            "pliegues": args.pliegues, "semilla_pliegues": args.semilla_pliegues, "semilla": args.semilla,
            "epoca_media": float(np.mean(epocas)), "minutos": round((time.time() - t0) / 60, 1)}
    for obj in OBJ:
        for m in ["Propuesto", "MATT"]:
            r = met[(met.modelo == m) & (met.objetivo == obj)].iloc[0]
            fila[f"auc_{obj}_{m}"] = r.auc
            fila[f"exbal_{obj}_{m}"] = r.exactitud_balanceada
            fila[f"f1_{obj}_{m}"] = r.f1_macro
        r = met[(met.modelo == "MATTns") & (met.objetivo == obj)].iloc[0]
        fila[f"auc_{obj}_MATTns"], fila[f"exbal_{obj}_MATTns"] = r.auc, r.exactitud_balanceada
        h2 = next(x for x in hip if x["objetivo"] == obj and x["hipotesis"] != "HE1"
                  and x["metrica"].startswith("exactitud balanceada"))
        fila[f"p_vs_MATTns_{obj}"] = h2["p"]
        h = next(x for x in hip if x["objetivo"] == obj and x["hipotesis"] == "HE1"
                 and x["metrica"].startswith("exactitud balanceada"))
        fila[f"he1_dif_{obj}"] = h.get("media_dif", np.nan)
        fila[f"he1_p_{obj}"] = h["p"]
        fila[f"he1_n_{obj}"] = h["n"]
        fila[f"he1_ic95_{obj}"] = json.dumps([round(v, 4) for v in h["ic95_bootstrap_dif_exbal"]])
    fila["config"] = json.dumps(cfg, sort_keys=True)
    anexar(args.salida / "resumen_cv.csv", fila)
    return fila


def mostrar_resumen(ruta):
    r = pd.read_csv(ruta).drop_duplicates(["variante", "huella", "pliegues", "semilla_pliegues", "semilla"], keep="last")
    cols = {"variante": "variante", "auc_atencion_Propuesto": "AUC at", "exbal_atencion_Propuesto": "ExBal at",
            "he1_p_atencion": "p HE1 at", "p_vs_MATTns_atencion": "p vs MATTns at",
            "auc_fatiga_Propuesto": "AUC fat", "exbal_fatiga_Propuesto": "ExBal fat",
            "he1_p_fatiga": "p HE1 fat", "p_vs_MATTns_fatiga": "p vs MATTns fat"}
    t = r.reindex(columns=list(cols)).rename(columns=cols)
    with pd.option_context("display.width", 250, "display.max_columns", 20):
        print(t.sort_values("p HE1 at").round(3).to_string(index=False))


# ---------------------------------------------------------------------------------------------
# Modo prueba
# ---------------------------------------------------------------------------------------------
def correr_prueba(nombre, cfg, disp, args):
    clips, rasgos, d = cargar(True, disp)
    part = clips["particion"].values
    i_tr, i_va, i_te = (np.where(part == p)[0] for p in ("Train", "Validation", "Test"))
    print(f"Train {len(i_tr)} | Validation {len(i_va)} | Test {len(i_te)}", flush=True)
    t0 = time.time()
    modelos = ajustar_referencias(clips, rasgos, i_tr, i_va, args.semilla, d["clips_ns"])
    umb = {k: u for k, (_, _, u) in modelos.items()}
    pred = clips.iloc[i_te][["clip_id", "sujeto"] + COLS].reset_index(drop=True)
    for k, (m, tabla, u) in modelos.items():
        pred[k] = m.predict_proba(tabla.iloc[i_te])
        pred[k + "_b"] = (pred[k] >= u).astype(int)
    prop = Propuesto(cfg, d, i_tr, i_va, args.semilla)
    p_va, p_te = prop.predict(i_va), prop.predict(i_te)
    for k, (obj, col) in enumerate(OBJ.items()):
        umb[f"Propuesto_{obj}"] = base.mejor_umbral(clips[col].values[i_va], p_va[:, k])
        pred[f"Propuesto_{obj}"] = p_te[:, k]
        pred[f"Propuesto_{obj}_b"] = (p_te[:, k] >= umb[f"Propuesto_{obj}"]).astype(int)
    met, ps, hip = evaluar(pred)

    # HE2: tasa de cambios de estado entre ventanas consecutivas de 2 s (igual que 2_train.py).
    # El propuesto estima con los cuadros 1..fin; si usa rasgos por clip, toma los de la ventana de 2 s
    # que termina en fin (los del clip completo incluirían cuadros futuros).
    vent = pd.read_csv(PROYECTO / "data" / "ventanas_prueba.csv", dtype={"clip_id": str, "sujeto": str})
    vent = vent[vent["clip_id"].isin(pred["clip_id"])].reset_index(drop=True)
    fila_de = dict(zip(clips["clip_id"].values[i_te], i_te))
    idx = vent["clip_id"].map(fila_de).values
    largos = np.minimum(vent["fin_cuadro"].values, d["L"].cpu().numpy()[idx])
    cv_ = vent[rasgos].values.astype(np.float32)
    if cfg["norm_sujeto"]:
        cv_ = normalizar_por_sujeto(vent["sujeto"].values, C=cv_)[1]
    p_v = prop.predict(idx, largos, cv_)
    for k, obj in enumerate(OBJ):
        vent[f"MATT_{obj}"] = (modelos[f"MATT_{obj}"][0].predict_proba(vent) >= umb[f"MATT_{obj}"]).astype(int)
        vent[f"Propuesto_{obj}"] = (p_v[:, k] >= umb[f"Propuesto_{obj}"]).astype(int)
    tasas = []
    for c, g in vent.sort_values("fin_cuadro").groupby("clip_id"):
        if len(g) < 2:
            continue
        f = {"clip_id": c, "sujeto": g["sujeto"].iat[0]}
        for obj in OBJ:
            for m in ["MATT", "Propuesto"]:
                v = g[f"{m}_{obj}"].values
                f[f"tau_{m}_{obj}"] = np.mean(v[1:] != v[:-1])
        tasas.append(f)
    tau = pd.DataFrame(tasas).groupby("sujeto").mean(numeric_only=True).reset_index()
    for obj in OBJ:
        r = base.prueba_pareada(tau[f"tau_Propuesto_{obj}"] - tau[f"tau_MATT_{obj}"], "less")
        hip.append({"hipotesis": "HE2", "objetivo": obj, "metrica": "tasa de cambios por sujeto",
                    "tau_MATT": tau[f"tau_MATT_{obj}"].mean(), "tau_Propuesto": tau[f"tau_Propuesto_{obj}"].mean(), **r})
    hip = pd.DataFrame(hip)

    carpeta = args.salida / "prueba" / f"{datetime.now():%Y%m%d_%H%M}_{nombre}"
    carpeta.mkdir(parents=True, exist_ok=True)
    pred.to_csv(carpeta / "predicciones_prueba.csv", index=False)
    met.to_csv(carpeta / "metricas_prueba.csv", index=False)
    ps.to_csv(carpeta / "metricas_por_sujeto.csv", index=False)
    tau.to_csv(carpeta / "tasa_cambios_por_sujeto.csv", index=False)
    hip.to_csv(carpeta / "pruebas_hipotesis.csv", index=False)
    json.dump({"variante": nombre, "config": cfg, "umbrales": umb, "epocas": prop.epocas},
              open(carpeta / "resumen.json", "w", encoding="utf-8"), indent=2, default=float)

    reg = {"fecha": datetime.now().strftime("%Y-%m-%d %H:%M"), "variante": nombre, "huella": huella(cfg),
           "semilla": args.semilla, "carpeta": carpeta.name, "minutos": round((time.time() - t0) / 60, 1)}
    for _, h in hip.iterrows():
        clave = f"{h.hipotesis}_{h.objetivo}_{'exactitud' if h.metrica == 'exactitud por sujeto' else 'p'}"
        reg[clave] = h.p
    reg["config"] = json.dumps(cfg, sort_keys=True)
    anexar(args.salida / "registro_evaluaciones_prueba.csv", reg)

    print("\nMétricas en prueba:")
    print(met.round(3).to_string(index=False))
    print("\nPruebas de hipótesis:")
    print(hip.drop(columns=["ic95_bootstrap_dif_exbal"], errors="ignore").round(4).to_string(index=False))
    n_prev = len(pd.read_csv(args.salida / "registro_evaluaciones_prueba.csv"))
    print(f"\nResultados en {carpeta}\nEvaluaciones en prueba registradas hasta ahora: {n_prev}")


# ---------------------------------------------------------------------------------------------
def leer_set(pares):
    extra = {}
    for p in pares or []:
        k, _, v = p.partition("=")
        if k not in DEF:
            sys.exit(f"Clave desconocida en --set: {k}. Claves válidas: {', '.join(DEF)}")
        try:
            extra[k] = json.loads(v)
        except json.JSONDecodeError:
            extra[k] = v
    return extra


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--modo", choices=["cv", "prueba"], default="cv")
    ap.add_argument("--variantes", nargs="+", choices=list(VARIANTES), help="por defecto, todas (solo en cv)")
    ap.add_argument("--set", nargs="+", metavar="CLAVE=VALOR", help="cambia la configuración, p. ej. c=48 lr=5e-4")
    ap.add_argument("--nombre", help="nombre del experimento (por defecto, variante + cambios de --set)")
    ap.add_argument("--pliegues", type=int, default=5)
    ap.add_argument("--semilla_pliegues", type=int, default=0)
    ap.add_argument("--semilla", type=int, default=42)
    ap.add_argument("--salida", type=Path, default=RAIZ / "local")
    ap.add_argument("--cpu", action="store_true")
    ap.add_argument("--confirmar", action="store_true", help="necesario para el modo prueba")
    ap.add_argument("--listar", action="store_true", help="muestra las variantes y termina")
    args = ap.parse_args()

    if args.listar:
        print("Configuración por defecto:", json.dumps(DEF))
        for n, (cambios, desc) in VARIANTES.items():
            print(f"  {n:18s} {desc}\n  {'':18s} {json.dumps(cambios)}")
        return
    extra = leer_set(args.set)
    nombres = args.variantes or list(VARIANTES)
    cfgs = {}
    for n in nombres:
        etiqueta = args.nombre if args.nombre and len(nombres) == 1 else n + ("+" + "+".join(args.set) if args.set else "")
        cfgs[etiqueta.replace("=", "")] = {**DEF, **VARIANTES[n][0], **extra}
    args.salida.mkdir(parents=True, exist_ok=True)
    disp = torch.device("cuda" if torch.cuda.is_available() and not args.cpu else "cpu")
    print(f"Dispositivo: {disp}" + (f" ({torch.cuda.get_device_name(0)})" if disp.type == "cuda" else ""), flush=True)

    if args.modo == "prueba":
        if len(cfgs) != 1:
            sys.exit("El modo prueba evalúa una sola variante: use --variantes <nombre>.")
        if not args.confirmar:
            sys.exit("El modo prueba usa la partición de prueba y queda registrado. Elija la variante con el "
                     "modo cv y repita con --confirmar.")
        nombre, cfg = next(iter(cfgs.items()))
        correr_prueba(nombre, cfg, disp, args)
        return

    clips, rasgos, d = cargar(False, disp)
    assert "Test" not in set(clips["particion"])
    print(f"Clips Train + Validation: {len(clips)} de {clips['sujeto'].nunique()} sujetos (prueba no cargada)", flush=True)
    pliegues = particiones_cv(clips, args.pliegues, args.semilla_pliegues)
    refs = referencias_cv(clips, rasgos, pliegues, args, d["clips_ns"])
    for nombre, cfg in cfgs.items():
        print(f"\n== {nombre} ==", flush=True)
        f = correr_cv(nombre, cfg, clips, d, pliegues, refs, args)
        for obj in OBJ:
            print(f"  {obj:8s} AUC {f[f'auc_{obj}_Propuesto']:.3f} (MATT {f[f'auc_{obj}_MATT']:.3f}) | "
                  f"ExBal {f[f'exbal_{obj}_Propuesto']:.3f} (MATT {f[f'exbal_{obj}_MATT']:.3f}) | "
                  f"HE1 dif {f[f'he1_dif_{obj}']:+.3f}, p = {f[f'he1_p_{obj}']:.4f} (n = {f[f'he1_n_{obj}']})",
                  flush=True)
    met = evaluar(refs.merge(clips[["clip_id", "sujeto"] + COLS], on="clip_id"))[0]
    print("\nReferencias en cv:\n" + met[["modelo", "objetivo", "auc", "exactitud_balanceada", "f1_macro"]]
          .round(3).to_string(index=False))
    print("\nResumen acumulado (local/resumen_cv.csv):")
    mostrar_resumen(args.salida / "resumen_cv.csv")


if __name__ == "__main__":
    main()
