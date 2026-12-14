import torch
import torch.nn as nn
import torch.nn.functional as F
from torchvision import transforms


class ReconstrutorPatchesTransformer(nn.Module):
    """
    Componente treinável com retropropagação sobre tokens de patch de um ViT
    pré-treinado sem anomalias (DINOv2).

    Aplica autoatenção entre patches (TransformerEncoderLayer) para modelar
    contexto global/estrutural da peça e reconstrói os tokens das camadas
    intermediárias a partir de imagens normais (one-class).
    """

    def __init__(
        self,
        embed_dim: int = 384,
        num_heads: int = 6,
        mlp_ratio: float = 2.0,
        dropout: float = 0.1,
        usar_atencao: bool = True,
    ):
        super().__init__()
        self.usar_atencao = usar_atencao
        self.proj_in = nn.Linear(embed_dim, embed_dim)
        self.norm_in = nn.LayerNorm(embed_dim)

        if usar_atencao:
            camada_attn = nn.TransformerEncoderLayer(
                d_model=embed_dim,
                nhead=num_heads,
                dim_feedforward=int(embed_dim * mlp_ratio),
                dropout=dropout,
                activation="gelu",
                batch_first=True,
                norm_first=True,
            )
            self.bloco_atencao = nn.TransformerEncoder(camada_attn, num_layers=1)
        else:
            # Variante sem autoatenção (útil para ablação: apenas MLP por patch)
            self.bloco_atencao = nn.Sequential(
                nn.Linear(embed_dim, int(embed_dim * mlp_ratio)),
                nn.GELU(),
                nn.Linear(int(embed_dim * mlp_ratio), embed_dim),
            )

        self.norm_out = nn.LayerNorm(embed_dim)
        self.proj_out = nn.Linear(embed_dim, embed_dim)

    def forward(self, tokens_alvo: torch.Tensor) -> torch.Tensor:
        """
        tokens_alvo: tensor (B, N_patches, D) extraído do backbone congelado.
        Retorna tokens reconstruídos com forma (B, N_patches, D).
        """
        h = self.norm_in(self.proj_in(tokens_alvo))
        if self.usar_atencao:
            h = self.bloco_atencao(h)
        else:
            h = h + self.bloco_atencao(h)
        return self.proj_out(self.norm_out(h))


class DetectorAnomaliaDINOv2(nn.Module):
    """
    Arquitetura completa para Trilha A:
    - Backbone auto-supervisionado DINOv2 (facebookresearch/dinov2) congelado.
    - Agregação de tokens de patch de camadas intermediárias.
    - Reconstrutor com autoatenção treinado via retropropagação em imagens normais.
    """

    def __init__(
        self,
        model_name: str = "dinov2_vits14",
        resolucao: int = 448,
        camadas: tuple = (3, 6, 9, 11),
        num_heads: int = 6,
        usar_atencao: bool = True,
        device: str = "cuda",
    ):
        super().__init__()
        assert resolucao % 14 == 0, "A resolução do DINOv2 deve ser múltipla de 14 (ex: 224, 448)."
        self.model_name = model_name
        self.resolucao = resolucao
        self.camadas = tuple(sorted(camadas))
        self.device = torch.device(device if torch.cuda.is_available() else "cpu")

        # Carrega exclusivamente pesos auto-supervisionados oficiais (sem anomalias)
        self.backbone = torch.hub.load("facebookresearch/dinov2", model_name)
        self.backbone.eval()
        for p in self.backbone.parameters():
            p.requires_grad = False

        self.patch_size = getattr(self.backbone, "patch_size", 14)
        self.embed_dim = getattr(self.backbone, "embed_dim", 384)
        self.backbone.to(self.device)

        self.reconstrutor = ReconstrutorPatchesTransformer(
            embed_dim=self.embed_dim,
            num_heads=num_heads,
            usar_atencao=usar_atencao,
        ).to(self.device)

        self.transform = transforms.Compose([
            transforms.Resize((resolucao, resolucao), interpolation=transforms.InterpolationMode.BICUBIC, antialias=True),
            transforms.ToTensor(),
            transforms.Normalize(mean=(0.485, 0.456, 0.406), std=(0.229, 0.224, 0.225)),
        ])

    @torch.no_grad()
    def extrair_tokens_intermediarios(self, imagens: torch.Tensor) -> torch.Tensor:
        """
        imagens: (B, 3, H, W) já normalizadas.
        Retorna tensor (B, N_patches, D) normalizado em L2 por camada e promediado.
        """
        self.backbone.eval()
        # get_intermediate_layers retorna lista de tensores (B, N_patches, D) para os blocos indicados
        feats_por_camada = self.backbone.get_intermediate_layers(
            imagens.to(self.device),
            n=list(self.camadas),
            reshape=False,
        )
        feats_norm = [F.normalize(f, dim=-1) for f in feats_por_camada]
        tokens_medios = torch.stack(feats_norm, dim=0).mean(dim=0)
        return F.normalize(tokens_medios, dim=-1)

    def forward_treino(self, imagens: torch.Tensor):
        """
        Retorna (tokens_alvo, tokens_rec, perda) para treinamento one-class.
        """
        self.reconstrutor.train()
        alvo = self.extrair_tokens_intermediarios(imagens)
        rec = self.reconstrutor(alvo)
        rec_norm = F.normalize(rec, dim=-1)

        # Perda combinando distância de cosseno (1 - cos_sim) e MSE nos tokens
        perda_cos = (1.0 - F.cosine_similarity(rec_norm, alvo, dim=-1)).mean()
        perda_mse = F.mse_loss(rec, alvo)
        perda = perda_cos + 0.5 * perda_mse
        return alvo, rec, perda

    @torch.no_grad()
    def pontuar_lote(self, imagens: torch.Tensor, top_frac: float = 0.01):
        """
        Retorna:
          escores: (B,) escore de anomalia por imagem (média dos patches mais anômalos)
          mapas_grade: (B, H_grid, W_grid) mapa de erro de reconstrução por patch
        """
        self.reconstrutor.eval()
        alvo = self.extrair_tokens_intermediarios(imagens)
        rec = self.reconstrutor(alvo)

        rec_norm = F.normalize(rec, dim=-1)
        erro_patch = 1.0 - F.cosine_similarity(rec_norm, alvo, dim=-1)  # (B, N_patches)

        h_grid = self.resolucao // self.patch_size
        w_grid = self.resolucao // self.patch_size
        mapas_grade = erro_patch.view(erro_patch.shape[0], h_grid, w_grid)

        n_patches = erro_patch.shape[1]
        k = max(1, int(round(n_patches * top_frac)))
        top_erros, _ = torch.topk(erro_patch, k=k, dim=-1)
        escores = top_erros.mean(dim=-1)

        return escores.cpu().numpy(), mapas_grade.cpu().numpy()
