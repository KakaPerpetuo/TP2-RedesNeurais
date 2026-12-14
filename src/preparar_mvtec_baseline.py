import os
import shutil
import argparse
import pandas as pd
import tp1_utils as U


def obter_categorias_oficiais(raiz_visa: str) -> list:
    """Obtém as 12 categorias oficiais a partir do CSV de referência ou das pastas válidas."""
    csv_ref = "results/baseline-resnet18.csv"
    if os.path.exists(csv_ref):
        df = pd.read_csv(csv_ref)
        cats = [c for c in df["categoria"].unique() if str(c).lower() not in ("media", "média", "mean")]
        return sorted(cats)

    pasta_visa = os.path.join(raiz_visa, "visa")
    return sorted([
        d for d in os.listdir(pasta_visa)
        if os.path.isdir(os.path.join(pasta_visa, d)) and d != "split_csv"
    ])


def criar_links_mvtec(raiz_visa: str, destino_mvtec: str):
    """
    Converte os splits oficiais de U.listar_amostras para a árvore MVTec-AD
    usando links simbólicos (zero duplicação de disco).
    """
    if os.path.exists(destino_mvtec):
        shutil.rmtree(destino_mvtec)

    categorias = obter_categorias_oficiais(raiz_visa)

    resumo = {}
    for cat in categorias:
        amostras_train = U.listar_amostras(raiz_visa, "visa", cat, split="train")
        amostras_test = U.listar_amostras(raiz_visa, "visa", cat, split="test")

        dir_train_good = os.path.join(destino_mvtec, cat, "train", "good")
        dir_test_good = os.path.join(destino_mvtec, cat, "test", "good")
        dir_test_anom = os.path.join(destino_mvtec, cat, "test", "anomaly")
        dir_gt_anom = os.path.join(destino_mvtec, cat, "ground_truth", "anomaly")

        for d in (dir_train_good, dir_test_good, dir_test_anom, dir_gt_anom):
            os.makedirs(d, exist_ok=True)

        # 1. Split Train (apenas amostras normais do kit)
        n_train = 0
        for a in amostras_train:
            if a.rotulo == 0:
                nome_arq = os.path.basename(a.imagem)
                os.symlink(os.path.abspath(a.imagem), os.path.join(dir_train_good, nome_arq))
                n_train += 1

        # 2. Split Test (normais -> test/good, anômalas -> test/anomaly + ground_truth/anomaly)
        n_test_good, n_test_anom = 0, 0
        for a in amostras_test:
            nome_arq = os.path.basename(a.imagem)
            stem, _ = os.path.splitext(nome_arq)

            if a.rotulo == 0:
                os.symlink(os.path.abspath(a.imagem), os.path.join(dir_test_good, nome_arq))
                n_test_good += 1
            else:
                os.symlink(os.path.abspath(a.imagem), os.path.join(dir_test_anom, nome_arq))
                if a.mascara and os.path.exists(a.mascara):
                    os.symlink(os.path.abspath(a.mascara), os.path.join(dir_gt_anom, f"{stem}_mask.png"))
                n_test_anom += 1

        resumo[cat] = (n_train, n_test_good, n_test_anom)

    return resumo


def auditar_pesos_baseline(baseline_dir: str):
    """
    Garante que o repositório do baseline não carrega checkpoints pré-treinados
    em datasets de anomalia (VisA/MVTec) e que não há arquivos .pth/.ckpt locais.
    """
    backbones_file = os.path.join(baseline_dir, "src", "backbones.py")
    with open(backbones_file, "r") as f:
        codigo = f.read()

    assert "torch.hub.load('facebookresearch/dinov2'" in codigo, (
        "ERRO DE AUDITORIA: Carregamento oficial facebookresearch/dinov2 não encontrado!"
    )

    pesos_locais = []
    for root, _, files in os.walk(baseline_dir):
        for file in files:
            if file.endswith((".pth", ".pt", ".ckpt", ".bin", ".safetensors")):
                pesos_locais.append(os.path.join(root, file))

    assert len(pesos_locais) == 0, f"ERRO DE AUDITORIA: Pesos locais encontrados: {pesos_locais}"
    return True


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--raiz_visa", default="/content/visa_data")
    parser.add_argument("--destino_mvtec", default="/content/visa_mvtec")
    parser.add_argument("--baseline_dir", default="baselines/AnomalyDINO")
    args = parser.parse_args()

    resumo = criar_links_mvtec(args.raiz_visa, args.destino_mvtec)
    auditar_pesos_baseline(args.baseline_dir)

    print(f"✅ Árvore MVTec-AD criada com links simbólicos em: {args.destino_mvtec}")
    print(f"{'Categoria':<15} | {'Train (Good)':<12} | {'Test (Good)':<11} | {'Test (Anom)':<11}")
    print("-" * 58)
    for cat, (tr, tg, ta) in resumo.items():
        print(f"{cat:<15} | {tr:<12} | {tg:<11} | {ta:<11}")
    print("\n✅ Auditoria de pesos OK: apenas DINOv2 auto-supervisionado (facebookresearch/dinov2).")
