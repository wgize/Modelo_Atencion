"""Compara variantes del modelo usando SOLO entrenamiento y validación de DAiSEE.

La partición de prueba se descarta al cargar los datos: este script nunca la evalúa.
Reutiliza las réplicas y el modelo base de 2_train.py, que no se modifica.

Métrica principal: AUC de validación, porque no depende del umbral. Como la mejor época se elige con esa
misma partición, el AUC de las redes es algo optimista. Las réplicas no usan validación para ajustarse,
así que la comparación de las redes con MATT no es totalmente equitativa; la comparación entre redes
(con y sin memoria) sí usa el mismo criterio.

Uso:  python experimentos/comparar_variantes.py [--semillas 42 43 44]
"""
import argparse
import importlib.util
import json
import time
from pathlib import Path

import numpy as np
import pandas as pd
import torch
import torch.nn as nn
import torch.nn.functional as F
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import roc_auc_score

RAIZ = Path(__file__).resolve().parent
PROYECTO = RAIZ.parent
SALIDA = RAIZ / "variantes_validacion"
spec = importlib.util.spec_from_file_location("base", PROYECTO / "2_train.py")
base = importlib.util.module_from_spec(spec)
spec.loader.exec_module(base)
COLS = list(base.OBJETIVOS.values())
FINES = [e - 1 for e in base.FINES_VENTANA[:-1]]


def resumir(h, largos):
    """Media y desviación de cada canal, solo sobre los cuadros reales del clip."""
    m = (torch.arange(h.shape[1], device=h.device)[None] < largos[:, None]).float().unsqueeze(-1)
    n = m.sum(1).clamp(min=1)
    mu = (h * m).sum(1) / n
    de = (((h - mu.unsqueeze(1)) ** 2 * m).sum(1) / n + 1e-5).sqrt()
    return torch.cat([mu, de], 1)


class BloquePorCuadro(nn.Module):
    """Igual que BloqueCausal, pero con núcleo 1: no combina cuadros distintos."""
    def __init__(self, c, abandono):
        super().__init__()
        self.conv, self.drop = nn.Conv1d(c, c, 1), nn.Dropout(abandono)

    def forward(self, x):
        # La normalización se hace por cuadro para no mezclar información de otros instantes.
        h = F.layer_norm(self.conv(x).transpose(1, 2), (x.shape[1],)).transpose(1, 2)
        return x + self.drop(F.gelu(h))


class BloqueTemporal(nn.Module):
    """Convolución causal dilatada con la misma normalización por cuadro."""
    def __init__(self, c, dilatacion, abandono):
        super().__init__()
        self.pad = 2 * dilatacion
        self.conv, self.drop = nn.Conv1d(c, c, 3, dilation=dilatacion), nn.Dropout(abandono)

    def forward(self, x):
        h = self.conv(F.pad(x, (self.pad, 0)))
        h = F.layer_norm(h.transpose(1, 2), (x.shape[1],)).transpose(1, 2)
        return x + self.drop(F.gelu(h))


class RedClip(nn.Module):
    """Red con una salida por clip.

    memoria=True: convoluciones causales + GRU. memoria=False: cada cuadro se procesa por separado.
    Ambas reciben los mismos rasgos y terminan con el mismo resumen (media y desviación).
    n_clip > 0 agrega los rasgos por clip que usa MATT.
    """
    def __init__(self, n_rasgos, c, abandono, memoria, n_clip=0):
        super().__init__()
        self.entrada = nn.Conv1d(n_rasgos, c, 1)
        if memoria:
            self.bloques = nn.Sequential(*[BloqueTemporal(c, d, abandono) for d in (1, 2, 4, 8)])
            self.gru = nn.GRU(c, c, batch_first=True)
        else:
            self.bloques = nn.Sequential(*[BloquePorCuadro(c, abandono) for _ in range(4)])
            self.gru = None
        self.drop = nn.Dropout(abandono)
        self.salida = nn.Linear(2 * c + n_clip, len(COLS))

    def forward(self, x, largos, clip):
        h = self.bloques(self.entrada(x.transpose(1, 2))).transpose(1, 2)
        if self.gru is not None:
            h, _ = self.gru(h)
        z = resumir(h, largos)
        if self.salida.in_features > z.shape[1]:
            z = torch.cat([z, clip], 1)
        return self.salida(self.drop(z))


class RedBase(nn.Module):
    """Modelo de 2_train.py: salida del último cuadro y pérdida auxiliar en las salidas intermedias."""
    def __init__(self, n_rasgos, c, abandono):
        super().__init__()
        self.red = base.ModeloTemporal(n_rasgos, canales=c, abandono=abandono)

    def forward(self, x, largos, clip):
        self.todo = self.red(x)
        return self.todo[torch.arange(len(x), device=x.device), (largos - 1).clamp(min=0)]


REG = {"c": 32, "abandono": 0.4, "lr": 3e-4, "wd": 1e-2}      # red más pequeña y regularizada
STD = {"c": 64, "abandono": 0.2, "lr": 1e-3, "wd": 1e-4}      # configuración de 2_train.py
VARIANTES = {
    "base_2_train":            {**STD, "tipo": "base"},
    "base_regularizado":       {**REG, "tipo": "base"},
    "sin_memoria":             {**REG, "tipo": "clip", "memoria": False},
    "con_memoria":             {**REG, "tipo": "clip", "memoria": True},
    "sin_memoria_mas_rasgos":  {**REG, "tipo": "clip", "memoria": False, "clip": True},
    "con_memoria_mas_rasgos":  {**REG, "tipo": "clip", "memoria": True, "clip": True},
}


def construir(cfg, n_rasgos, n_clip):
    if cfg["tipo"] == "base":
        return RedBase(n_rasgos, cfg["c"], cfg["abandono"])
    return RedClip(n_rasgos, cfg["c"], cfg["abandono"], cfg["memoria"], n_clip if cfg.get("clip") else 0)


def entrenar(cfg, semilla, d, disp, epocas, paciencia):
    base.fijar_semilla(semilla)
    modelo = construir(cfg, d["Xtr"].shape[2], d["Ctr"].shape[1]).to(disp)
    opt = torch.optim.AdamW(modelo.parameters(), lr=cfg["lr"], weight_decay=cfg["wd"])
    pos = d["Ytr"].mean(0)
    peso = (1 - pos) / pos.clamp(min=1e-6)
    mejor, espera, res = -1.0, 0, None
    for ep in range(1, epocas + 1):
        modelo.train()
        perm = torch.randperm(len(d["Xtr"]))
        for i in range(0, len(perm), 64):
            b = perm[i:i + 64].to(disp)
            x, y, l = d["Xtr"][b], d["Ytr"][b], d["Ltr"][b]
            perdida = F.binary_cross_entropy_with_logits(modelo(x, l, d["Ctr"][b]), y, pos_weight=peso)
            if cfg["tipo"] == "base":
                fines = torch.tensor(FINES, device=disp)
                inter = modelo.todo[:, fines]
                val = (fines[None] < l[:, None]).float().unsqueeze(-1)
                aux = F.binary_cross_entropy_with_logits(inter, y.unsqueeze(1).expand_as(inter),
                                                         pos_weight=peso, reduction="none")
                perdida = perdida + 0.3 * (aux * val).sum() / val.sum().clamp(min=1) / len(COLS)
            opt.zero_grad(set_to_none=True)
            perdida.backward()
            nn.utils.clip_grad_norm_(modelo.parameters(), 1.0)
            opt.step()
        modelo.eval()
        with torch.no_grad():
            p = torch.cat([torch.sigmoid(modelo(d["Xva"][i:i + 256], d["Lva"][i:i + 256], d["Cva"][i:i + 256]))
                           for i in range(0, len(d["Xva"]), 256)]).cpu().numpy()
        aucs = [roc_auc_score(d["yva"][:, k], p[:, k]) for k in range(len(COLS))]
        if np.mean(aucs) > mejor:
            mejor, espera = float(np.mean(aucs)), 0
            res = {"auc_atencion": aucs[0], "auc_aburrimiento": aucs[1], "epoca": ep}
        else:
            espera += 1
            if espera >= paciencia:
                break
    return {**res, "parametros": sum(q.numel() for q in modelo.parameters())}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--semillas", type=int, nargs="+", default=[42, 43, 44])
    ap.add_argument("--epocas", type=int, default=40)
    ap.add_argument("--paciencia", type=int, default=8)
    args = ap.parse_args()
    SALIDA.mkdir(parents=True, exist_ok=True)
    datos = PROYECTO / "data"

    clips = pd.read_csv(datos / "daisee_preparado.csv", dtype={"clip_id": str, "sujeto": str})
    clips = clips[clips["particion"].isin(["Train", "Validation"])].reset_index(drop=True)  # sin prueba
    assert set(clips["particion"]) == {"Train", "Validation"}
    rasgos = json.load(open(datos / "preprocesamiento.json", encoding="utf-8"))["rasgos"]
    sec = np.load(datos / "secuencias.npz", allow_pickle=False)
    orden = pd.Series(np.arange(len(sec["clip_id"])), index=sec["clip_id"].astype(str))
    idx = orden.loc[clips["clip_id"]].values
    X, L = sec["X"][idx].astype(np.float32), sec["largo"][idx].astype(np.int64)
    Y, C = clips[COLS].values.astype(np.float32), clips[rasgos].values.astype(np.float32)
    tr, va = (clips["particion"] == "Train").values, (clips["particion"] == "Validation").values
    assert not set(clips.loc[tr, "sujeto"]) & set(clips.loc[va, "sujeto"]), "hay sujetos repetidos"

    disp = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    d = {"yva": Y[va]}
    for k, v in {"X": X, "L": L, "Y": Y, "C": C}.items():
        d[k + "tr"], d[k + "va"] = torch.from_numpy(v[tr]).to(disp), torch.from_numpy(v[va]).to(disp)
    print(f"{disp} | Train {tr.sum()} | Validación {va.sum()} | prueba: no se carga en la comparación", flush=True)

    filas = []

    def guardar(nombre, semilla, r):
        filas.append({"variante": nombre, "semilla": semilla, **r,
                      "auc_medio": (r["auc_atencion"] + r["auc_aburrimiento"]) / 2})
        pd.DataFrame(filas).to_csv(SALIDA / "resultados_por_semilla.csv", index=False)
        f = filas[-1]
        print(f"{nombre:24s} semilla {semilla}: atención {f['auc_atencion']:.3f} | aburrimiento "
              f"{f['auc_aburrimiento']:.3f} | media {f['auc_medio']:.3f}", flush=True)

    # Referencias: deterministas o casi, por lo que se calculan una vez
    grupos = {g: [c for c in cs if c in rasgos] for g, cs in base.GRUPOS.items()}
    grupos = {g: cs for g, cs in grupos.items() if cs}
    dtr, dva = clips[tr], clips[va]
    referencias = {
        "ref_ALEBk": lambda y: base.ALEBk("parpadeos_min").fit(dtr, y).predict_proba(dva),
        "ref_MATT": lambda y: base.MATT(grupos, 42).fit(dtr, y).predict_proba(dva),
        "ref_logistica_11_rasgos": lambda y: LogisticRegression(class_weight="balanced", max_iter=1000)
            .fit(dtr[rasgos].values, y).predict_proba(dva[rasgos].values)[:, 1],
    }
    for nombre, f in referencias.items():
        a = [roc_auc_score(dva[c].values, f(dtr[c].values)) for c in COLS]
        guardar(nombre, 42, {"auc_atencion": a[0], "auc_aburrimiento": a[1], "epoca": 0, "parametros": 0})

    for nombre, cfg in VARIANTES.items():
        for s in args.semillas:
            t0 = time.time()
            r = entrenar(cfg, s, d, disp, args.epocas, args.paciencia)
            guardar(nombre, s, {**r, "segundos": round(time.time() - t0, 1)})

    res = pd.DataFrame(filas).groupby("variante").agg(
        semillas=("semilla", "count"),
        atencion=("auc_atencion", "mean"), atencion_de=("auc_atencion", "std"),
        aburrimiento=("auc_aburrimiento", "mean"), aburrimiento_de=("auc_aburrimiento", "std"),
        media=("auc_medio", "mean"), media_de=("auc_medio", "std"),
        parametros=("parametros", "first")).sort_values("media", ascending=False).round(4)
    res.to_csv(SALIDA / "resumen.csv")
    print("\nAUC de validación (media y desviación entre semillas):\n" + res.to_string(), flush=True)
    if disp.type == "cuda":
        print(f"Pico de VRAM: {torch.cuda.max_memory_allocated() / 2**30:.2f} GB")


if __name__ == "__main__":
    main()
