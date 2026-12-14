import copy
import os
import sys
from typing import Dict, Optional, Tuple

import numpy as np
from PIL import Image
from scipy.ndimage import gaussian_filter
import torch
from torch.utils.data import DataLoader, Dataset
import torch.nn.functional as F

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import tp1_utils as U
from modelo_transformer import DetectorAnomaliaDINOv2


class DatasetImagensNormais(Dataset):
    """Carrega exclusivamente amostras normais (rotulo == 0) de um split oficial."""

    def __init__(self, raiz: str, dataset: str, categoria: str, split: str, transform):
        amostras = U.listar_amostras(raiz, dataset, categoria, split)
        self.normais = [a for a in amostras if int(a.rotulo) == 0]
        assert len(self.normais) > 0, f"Nenhuma amostra normal em {categoria}/{split}"
        self.transform = transform

    def __len__(self) -> int:
        return len(self.normais)

    def __getitem__(self, idx: int) -> torch.Tensor:
        amostra = self.normais[idx]
        with Image.open(amostra.imagem) as img:
            rgb = img.convert("RGB")
        return self.transform(rgb)


def _autocast_context(device: torch.device):
    if device.type == "cuda":
        dtype = torch.bfloat16 if torch.cuda.is_bf16_supported() else torch.float16
        return torch.autocast(device_type="cuda", dtype=dtype)
    return torch.autocast(device_type="cpu", enabled=False)


def calcular_perda_reconstrucao(alvo: torch.Tensor, rec: torch.Tensor) -> torch.Tensor:
    rec_norm = F.normalize(rec, dim=-1)
    perda_cos = (1.0 - F.cosine_similarity(rec_norm, alvo, dim=-1)).mean()
    perda_mse = F.mse_loss(rec, alvo)
    return perda_cos + 0.5 * perda_mse


@torch.no_grad()
def avaliar_perda_val(modelo: DetectorAnomaliaDINOv2, loader_val: DataLoader) -> float:
    modelo.reconstrutor.eval()
    perdas = []
    for batch in loader_val:
        batch = batch.to(modelo.device, non_blocking=True)
        with _autocast_context(modelo.device):
            alvo = modelo.extrair_tokens_intermediarios(batch)
            rec = modelo.reconstrutor(alvo)
            perda = calcular_perda_reconstrucao(alvo, rec)
        perdas.append(float(perda.item()))
    return float(np.mean(perdas)) if perdas else float("inf")


def treinar_categoria(
    modelo: DetectorAnomaliaDINOv2,
    raiz: str = "/content/visa_data",
    dataset: str = "visa",
    categoria: str = "pcb1",
    epocas: int = 25,
    batch_size: int = 8,
    lr: float = 3e-4,
    weight_decay: float = 1e-4,
    paciencia: int = 5,
    num_workers: int = 2,
    checkpoint_path: Optional[str] = None,
) -> Dict[str, object]:
    """
    Treina apenas o componente treinável (reconstrutor) nas imagens normais de `train`
    e aplica early stopping exclusivamente na perda das imagens normais de `val` (R1).
    """
    ds_train = DatasetImagensNormais(raiz, dataset, categoria, "train", modelo.transform)
    ds_val = DatasetImagensNormais(raiz, dataset, categoria, "val", modelo.transform)

    loader_train = DataLoader(
        ds_train,
        batch_size=batch_size,
        shuffle=True,
        num_workers=num_workers,
        pin_memory=(modelo.device.type == "cuda"),
    )
    loader_val = DataLoader(
        ds_val,
        batch_size=batch_size,
        shuffle=False,
        num_workers=num_workers,
        pin_memory=(modelo.device.type == "cuda"),
    )

    parametros_treinaveis = [p for p in modelo.reconstrutor.parameters() if p.requires_grad]
    otimizador = torch.optim.AdamW(parametros_treinaveis, lr=lr, weight_decay=weight_decay)

    melhor_val_loss = float("inf")
    melhor_estado = copy.deepcopy(modelo.reconstrutor.state_dict())
    melhor_epoca = 0
    sem_melhora = 0
    historico = []

    for epoca in range(1, epocas + 1):
        modelo.reconstrutor.train()
        perdas_treino = []

        for batch in loader_train:
            batch = batch.to(modelo.device, non_blocking=True)
            otimizador.zero_grad(set_to_none=True)

            with _autocast_context(modelo.device):
                alvo = modelo.extrair_tokens_intermediarios(batch)
                rec = modelo.reconstrutor(alvo)
                perda = calcular_perda_reconstrucao(alvo, rec)

            perda.backward()
            torch.nn.utils.clip_grad_norm_(parametros_treinaveis, max_norm=1.0)
            otimizador.step()
            perdas_treino.append(float(perda.item()))

        train_loss = float(np.mean(perdas_treino))
        val_loss = avaliar_perda_val(modelo, loader_val)
        historico.append({"epoca": epoca, "train_loss": train_loss, "val_loss": val_loss})

        if val_loss < melhor_val_loss - 1e-6:
            melhor_val_loss = val_loss
            melhor_estado = copy.deepcopy(modelo.reconstrutor.state_dict())
            melhor_epoca = epoca
            sem_melhora = 0
        else:
            sem_melhora += 1

        print(
            f"[{categoria}] Época {epoca:02d}/{epocas:02d} | "
            f"train_loss={train_loss:.5f} | val_loss={val_loss:.5f} | "
            f"best_val={melhor_val_loss:.5f} (ep {melhor_epoca}, sem_melhora={sem_melhora})"
        )

        if sem_melhora >= paciencia:
            print(f"[{categoria}] Early stopping ativado na época {epoca} (paciência={paciencia}).")
            break

    # Restaura o melhor estado segundo a perda de validação
    modelo.reconstrutor.load_state_dict(melhor_estado)

    if checkpoint_path is not None:
        os.makedirs(os.path.dirname(checkpoint_path), exist_ok=True)
        torch.save(
            {
                "categoria": categoria,
                "melhor_epoca": melhor_epoca,
                "melhor_val_loss": melhor_val_loss,
                "reconstrutor_state_dict": melhor_estado,
                "config": {
                    "model_name": modelo.model_name,
                    "resolucao": modelo.resolucao,
                    "camadas": modelo.camadas,
                },
            },
            checkpoint_path,
        )

    return {
        "melhor_epoca": melhor_epoca,
        "melhor_val_loss": melhor_val_loss,
        "historico": historico,
    }


@torch.no_grad()
def prever_e_avaliar_categoria(
    modelo: DetectorAnomaliaDINOv2,
    raiz: str = "/content/visa_data",
    dataset: str = "visa",
    categoria: str = "pcb1",
    top_frac: float = 0.01,
    sigma_suavizacao: float = 4.0,
    batch_size: int = 8,
    num_workers: int = 2,
) -> Tuple[Dict[str, float], np.ndarray, np.ndarray]:
    """
    Executa inferência no split `test` na ordem exata do `AnomalyDataset`,
    gera escores s(x) e mapas A(x) em (256, 256) e avalia via `tp1_utils.avaliar_categoria`.
    """
    ds_test = U.AnomalyDataset(raiz, dataset, categoria, split="test", transform=modelo.transform)
    loader_test = DataLoader(
        ds_test,
        batch_size=batch_size,
        shuffle=False,
        num_workers=num_workers,
        pin_memory=(modelo.device.type == "cuda"),
    )

    rotulos_list = []
    mascaras_list = []
    escores_list = []
    mapas_list = []

    for batch in loader_test:
        imagens = batch["image"].to(modelo.device, non_blocking=True)
        rotulos_list.append(batch["label"].numpy().astype(np.int64))
        mascaras_list.append(batch["mask"][:, 0].numpy().astype(np.float32))

        with _autocast_context(modelo.device):
            escores_b, mapas_grade_b = modelo.pontuar_lote(imagens, top_frac=top_frac)

        escores_list.append(escores_b.astype(np.float64))

        for mapa_g in mapas_grade_b:
            mapa_suave = gaussian_filter(mapa_g.astype(np.float32), sigma=sigma_suavizacao)
            mapa_256 = U.mapa_para_eval(torch.from_numpy(mapa_suave)[None])[0]
            mapas_list.append(mapa_256)

    rotulos = np.concatenate(rotulos_list, axis=0)
    escores = np.concatenate(escores_list, axis=0)
    mascaras = np.concatenate(mascaras_list, axis=0)
    mapas = np.stack(mapas_list, axis=0)

    metricas = U.avaliar_categoria(rotulos, escores, mascaras=mascaras, mapas=mapas)
    return metricas, escores, mapas
