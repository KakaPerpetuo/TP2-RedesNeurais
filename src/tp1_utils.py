"""
tp1_utils.py — funções mínimas do TP1 de BCC406 (Redes Neurais e Aprendizagem
em Profundidade, DECOM/UFOP): carregamento dos dados, pré-processamento e
AVALIAÇÃO OFICIAL da competição de detecção de anomalias.

NÃO altere as funções de avaliação (seção 3). Os números informados no
formulário devem ser produzidos por `avaliar_categoria` / `avaliar_dataset`.

Estrutura esperada (depois de descompactar os .zip em uma mesma pasta RAIZ):

    RAIZ/
      visa/split.csv  +  visa/<categoria>/Data/{Images,Masks}/...
      mvtec_ad2/<categoria>/{train/good, validation/good,
                             test_public/{good,bad,ground_truth/bad}}
"""

from __future__ import annotations

import csv
import os
import random
from dataclasses import dataclass
from typing import Dict, List, Optional, Sequence

import numpy as np
import torch
from PIL import Image
from torch.utils.data import Dataset
from torchvision import transforms as T

# ---------------------------------------------------------------------------
# 0. Constantes
# ---------------------------------------------------------------------------

CATEGORIAS: Dict[str, List[str]] = {
    "visa": [
        "candle", "capsules", "cashew", "chewinggum", "fryum", "macaroni1",
        "macaroni2", "pcb1", "pcb2", "pcb3", "pcb4", "pipe_fryum",
    ],
    "mvtec_ad2": [
        "can", "fruit_jelly", "rice", "sheet_metal", "vial", "wallplugs",
        "walnuts",
    ],
}

#: Resolução OFICIAL de avaliação pixel a pixel (máscaras e mapas em 256x256).
EVAL_SIZE = 256

#: Fração das imagens normais de treino do VisA separada como validação.
#: No MVTec-AD2 a validação oficial (validation/good) é usada.
VAL_FRAC = 0.10

IMAGENET_MEAN = (0.485, 0.456, 0.406)
IMAGENET_STD = (0.229, 0.224, 0.225)


def fixar_semente(seed: int = 42) -> None:
    """Fixa as sementes de python, numpy e torch (reprodutibilidade)."""
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)


# ---------------------------------------------------------------------------
# 1. Carregamento dos dados
# ---------------------------------------------------------------------------

@dataclass
class Amostra:
    imagem: str             # caminho da imagem
    rotulo: int             # 0 = normal, 1 = anômala
    mascara: Optional[str]  # caminho da máscara (None para imagens normais)
    defeito: str            # "good" ou o tipo de defeito


def _separar_validacao(amostras: List[Amostra], split: str) -> List[Amostra]:
    """Separação determinística treino/validação das imagens normais."""
    amostras = sorted(amostras, key=lambda a: a.imagem)
    rng = random.Random(0)          # semente fixa: todos têm a MESMA validação
    idx = list(range(len(amostras)))
    rng.shuffle(idx)
    n_val = max(1, int(round(VAL_FRAC * len(amostras))))
    val = set(idx[:n_val])
    if split == "val":
        return [amostras[i] for i in sorted(val)]
    return [amostras[i] for i in range(len(amostras)) if i not in val]


def _listar_visa(raiz, categoria, split):
    base = os.path.join(raiz, "visa")
    alvo = "train" if split in ("train", "val", "train_full") else "test"
    am = []
    with open(os.path.join(base, "split.csv")) as fh:
        for r in csv.DictReader(fh):
            if r["category"] != categoria or r["split"] != alvo:
                continue
            rot = int(r["label"])
            m = os.path.join(base, r["mask"]) if rot == 1 and r["mask"] else None
            am.append(Amostra(os.path.join(base, r["image"]), rot, m,
                              "good" if rot == 0 else "anomaly"))
    if alvo == "train" and split != "train_full":
        am = _separar_validacao(am, split)
    return am


def _listar_ad2(raiz, categoria, split):
    base = os.path.join(raiz, "mvtec_ad2", categoria)

    def pngs(p):
        return [os.path.join(p, f) for f in sorted(os.listdir(p)) if f.endswith(".png")]

    if split in ("train", "val", "train_full"):
        tr = [Amostra(p, 0, None, "good") for p in pngs(os.path.join(base, "train", "good"))]
        va = [Amostra(p, 0, None, "good") for p in pngs(os.path.join(base, "validation", "good"))]
        return {"train": tr, "val": va, "train_full": tr + va}[split]
    am = [Amostra(p, 0, None, "good") for p in pngs(os.path.join(base, "test_public", "good"))]
    gt = os.path.join(base, "test_public", "ground_truth", "bad")
    for p in pngs(os.path.join(base, "test_public", "bad")):
        nome = os.path.basename(p)[:-4] + "_mask.png"
        am.append(Amostra(p, 1, os.path.join(gt, nome), "bad"))
    return am


def listar_amostras(raiz: str, dataset: str, categoria: str, split: str) -> List[Amostra]:
    """Lista as amostras de uma categoria.

    split:
      - "train"      : imagens normais de treino (sem a validação)
      - "val"        : imagens normais de validação (seleção de modelo/limiar)
      - "train_full" : train + val
      - "test"       : imagens de teste (normais e anômalas) — SÓ PARA AVALIAÇÃO
    """
    if dataset not in CATEGORIAS:
        raise ValueError(f"dataset deve ser um de {list(CATEGORIAS)}")
    if categoria not in CATEGORIAS[dataset]:
        raise ValueError(f"categoria '{categoria}' não existe em {dataset}")
    fn = {"visa": _listar_visa, "mvtec_ad2": _listar_ad2}[dataset]
    return fn(raiz, categoria, split)


def carregar_mascara(caminho: Optional[str], tamanho: int = EVAL_SIZE) -> np.ndarray:
    """Máscara binária (tamanho x tamanho), uint8 em {0,1}.

    Funciona com máscaras {0,255} (MVTec-AD2) e {0,1} (VisA). Imagens normais
    (caminho None) recebem uma máscara toda zero.
    """
    if caminho is None:
        return np.zeros((tamanho, tamanho), dtype=np.uint8)
    m = Image.open(caminho).convert("L").resize((tamanho, tamanho), Image.NEAREST)
    return (np.asarray(m) > 0).astype(np.uint8)


class AnomalyDataset(Dataset):
    """Dataset PyTorch comum aos dois benchmarks.

    Cada item é um dicionário com:
      image   : tensor (3, H, W) após `transform`
      label   : 0 (normal) ou 1 (anômala)
      mask    : tensor (1, EVAL_SIZE, EVAL_SIZE) em {0,1} — resolução oficial
      path    : caminho da imagem
      defect  : tipo de defeito ("good" para normais)
    """

    def __init__(self, raiz: str, dataset: str, categoria: str, split: str = "train",
                 transform=None):
        self.amostras = listar_amostras(raiz, dataset, categoria, split)
        self.transform = transform or transformacao_padrao()

    def __len__(self):
        return len(self.amostras)

    def __getitem__(self, i):
        a = self.amostras[i]
        img = Image.open(a.imagem).convert("RGB")
        return {
            "image": self.transform(img),
            "label": a.rotulo,
            "mask": torch.from_numpy(carregar_mascara(a.mascara))[None].float(),
            "path": a.imagem,
            "defect": a.defeito,
        }


# ---------------------------------------------------------------------------
# 2. Pré-processamento
# ---------------------------------------------------------------------------

def transformacao_padrao(tamanho: int = 256, recorte: Optional[int] = None):
    """Redimensiona, (opcionalmente) recorta o centro e normaliza (ImageNet).

    ATENÇÃO: se usar `recorte`, o mapa de anomalia cobre só o centro da
    imagem; redimensione-o de volta com `mapa_para_eval(..., recorte=...)`
    antes de avaliar, ou prefira recorte=None.
    """
    t = [T.Resize((tamanho, tamanho), interpolation=T.InterpolationMode.BILINEAR)]
    if recorte is not None:
        t.append(T.CenterCrop(recorte))
    t += [T.ToTensor(), T.Normalize(IMAGENET_MEAN, IMAGENET_STD)]
    return T.Compose(t)


def desnormalizar(x: torch.Tensor) -> np.ndarray:
    """Tensor normalizado (3,H,W) -> imagem RGB (H,W,3) em [0,1] para plotar."""
    m = torch.tensor(IMAGENET_MEAN, device=x.device)[:, None, None]
    s = torch.tensor(IMAGENET_STD, device=x.device)[:, None, None]
    return (x * s + m).clamp(0, 1).permute(1, 2, 0).cpu().numpy()


def mapa_para_eval(mapas: torch.Tensor, tamanho_entrada: Optional[int] = None,
                   recorte: Optional[int] = None) -> np.ndarray:
    """Converte mapas de anomalia (N,h,w) ou (N,1,h,w) para (N,256,256).

    Se a entrada foi recortada no centro (`recorte`) a partir de
    `tamanho_entrada`, o mapa é reposicionado no quadro completo e a borda
    recebe o menor valor do próprio mapa.
    """
    m = torch.as_tensor(mapas, dtype=torch.float32)
    if m.dim() == 3:
        m = m[:, None]
    if recorte is not None:
        assert tamanho_entrada is not None, "informe tamanho_entrada junto com recorte"
        m = torch.nn.functional.interpolate(m, size=(recorte, recorte), mode="bilinear",
                                            align_corners=False)
        pad = (tamanho_entrada - recorte) // 2
        cheio = m.amin(dim=(2, 3), keepdim=True).expand(-1, -1, tamanho_entrada,
                                                        tamanho_entrada).clone()
        cheio[:, :, pad:pad + recorte, pad:pad + recorte] = m
        m = cheio
    m = torch.nn.functional.interpolate(m, size=(EVAL_SIZE, EVAL_SIZE), mode="bilinear",
                                        align_corners=False)
    return m[:, 0].cpu().numpy()


# ---------------------------------------------------------------------------
# 3. AVALIAÇÃO OFICIAL (não altere)
# ---------------------------------------------------------------------------

def _trapz(y, x):
    return float(np.trapezoid(y, x)) if hasattr(np, "trapezoid") else float(np.trapz(y, x))


def auroc_imagem(rotulos: Sequence[int], escores: Sequence[float]) -> float:
    """AUROC de imagem: rótulos 0/1 e escores (maior = mais anômalo)."""
    from sklearn.metrics import roc_auc_score
    y = np.asarray(rotulos).astype(int)
    s = np.asarray(escores, dtype=np.float64).ravel()
    if s.shape[0] != y.shape[0]:
        raise ValueError("número de escores diferente do número de imagens")
    if not np.all(np.isfinite(s)):
        raise ValueError("há escores NaN/inf")
    return float(roc_auc_score(y, s))


def _checar_mapas(mascaras, mapas):
    gt = np.asarray(mascaras).astype(bool)
    if gt.ndim == 4:
        gt = gt[:, 0]
    mp = np.asarray(mapas, dtype=np.float64)
    if mp.ndim == 4:
        mp = mp[:, 0]
    if gt.shape != mp.shape or gt.shape[1:] != (EVAL_SIZE, EVAL_SIZE):
        raise ValueError(f"mapas {mp.shape} e máscaras {gt.shape} devem ser "
                         f"(N,{EVAL_SIZE},{EVAL_SIZE}); use mapa_para_eval()")
    if not np.all(np.isfinite(mp)):
        raise ValueError("há valores NaN/inf nos mapas")
    return gt, mp


def auroc_pixel(mascaras, mapas) -> float:
    """AUROC pixel a pixel sobre todas as imagens de teste da categoria."""
    from sklearn.metrics import roc_auc_score
    gt, mp = _checar_mapas(mascaras, mapas)
    return float(roc_auc_score(gt.ravel(), mp.ravel()))


def au_pro(mascaras, mapas, fpr_limite: float = 0.30) -> float:
    """Área sob a curva PRO até FPR = fpr_limite, normalizada para [0,1].

    PRO (per-region overlap): para cada limiar, média — sobre TODAS as regiões
    conexas (8-conectividade) das máscaras de teste — da fração de cada região
    marcada como anômala. O eixo x é a taxa de falsos positivos nos pixels
    normais. Cálculo exato (todos os limiares), como em Bergmann et al.
    """
    from scipy import ndimage
    gt, mp = _checar_mapas(mascaras, mapas)
    peso_pro = np.zeros(gt.shape, dtype=np.float64)
    n_regioes = 0
    estrutura = np.ones((3, 3), dtype=int)
    for i in range(gt.shape[0]):
        rot, n = ndimage.label(gt[i], structure=estrutura)
        if n == 0:
            continue
        areas = np.bincount(rot.ravel()).astype(np.float64)
        w = np.zeros_like(areas)
        w[1:] = 1.0 / areas[1:]
        peso_pro[i] = w[rot]
        n_regioes += n
    if n_regioes == 0:
        return float("nan")
    peso_pro = (peso_pro / n_regioes).ravel()
    normal = (~gt).ravel()
    peso_fpr = normal / normal.sum()

    s = mp.ravel()
    ordem = np.argsort(-s, kind="mergesort")
    s = s[ordem]
    pro = np.cumsum(peso_pro[ordem])
    fpr = np.cumsum(peso_fpr[ordem])
    fim = np.r_[np.nonzero(np.diff(s))[0], s.size - 1]    # empates: último índice
    fpr = np.r_[0.0, fpr[fim]]
    pro = np.r_[0.0, pro[fim]]

    k = np.searchsorted(fpr, fpr_limite, side="right")
    x, y = fpr[:k], pro[:k]
    if x[-1] < fpr_limite and k < fpr.size:
        t = (fpr_limite - fpr[k - 1]) / (fpr[k] - fpr[k - 1])
        x = np.r_[x, fpr_limite]
        y = np.r_[y, pro[k - 1] + t * (pro[k] - pro[k - 1])]
    return _trapz(y, x) / fpr_limite


def avaliar_categoria(rotulos, escores, mascaras=None, mapas=None) -> Dict[str, float]:
    """Avaliação OFICIAL de uma categoria.

    rotulos  : (N,) 0/1 das imagens de teste, na ordem de `listar_amostras(..., "test")`
    escores  : (N,) escore de anomalia por imagem (maior = mais anômalo)
    mascaras : (N,256,256) máscaras oficiais (campo "mask" do AnomalyDataset)
    mapas    : (N,256,256) mapas de anomalia (use mapa_para_eval)

    Retorna {"img_auroc", "px_auroc", "au_pro"} em porcentagem.
    """
    r = {"img_auroc": 100 * auroc_imagem(rotulos, escores),
         "px_auroc": float("nan"), "au_pro": float("nan")}
    if mapas is not None:
        if mascaras is None:
            raise ValueError("para avaliar mapas é preciso passar as máscaras")
        r["px_auroc"] = 100 * auroc_pixel(mascaras, mapas)
        r["au_pro"] = 100 * au_pro(mascaras, mapas)
    return r


def avaliar_dataset(resultados: Dict[str, Dict[str, float]], dataset: str):
    """Tabela (pandas) por categoria + linha 'MEDIA'. Exige TODAS as categorias."""
    import pandas as pd
    faltando = [c for c in CATEGORIAS[dataset] if c not in resultados]
    if faltando:
        raise ValueError(f"faltam categorias de {dataset}: {faltando}")
    df = pd.DataFrame([{"dataset": dataset, "categoria": c, **resultados[c]}
                       for c in CATEGORIAS[dataset]])
    media = {"dataset": dataset, "categoria": "MEDIA",
             **df[["img_auroc", "px_auroc", "au_pro"]].mean().to_dict()}
    return pd.concat([df, pd.DataFrame([media])], ignore_index=True)


def salvar_submissao(tabelas, nome_arquivo: str) -> str:
    """Concatena as tabelas de `avaliar_dataset` e grava o CSV da submissão."""
    import pandas as pd
    df = pd.concat(list(tabelas), ignore_index=True).round(2)
    df.to_csv(nome_arquivo, index=False)
    print(df[df.categoria == "MEDIA"].to_string(index=False))
    return nome_arquivo
