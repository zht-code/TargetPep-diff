import os
import math
import json
import random
import argparse
from dataclasses import dataclass
from typing import List, Dict, Tuple, Optional

import pandas as pd
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.data import Dataset, DataLoader

from Bio.PDB import PDBParser
from Bio.Data.IUPACData import protein_letters_3to1

# -----------------------------
# 1) Utils: Reproducibility
# -----------------------------
def set_seed(seed: int = 42):
    """
    【作用】
    固定随机种子，保证实验可复现（同一参数/同一数据，训练与采样的随机性一致）。

    【为什么要这样做】
    你的训练里存在大量随机过程：
    - DataLoader shuffle
    - diffusion 加噪 (torch.randn_like)
    - few-shot support sampling (random.choice)
    - GAN 对抗训练的不稳定性也会放大随机差异
    不固定 seed，loss 曲线、生成结果会在不同运行间明显漂移，
    审稿/复现实验时会很被动。

    【注意】
    torch.cuda.manual_seed_all 只在有 GPU 时生效；
    如果你用多卡/分布式，还需要额外固定 cudnn deterministic 选项。
    """
    random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)

# -----------------------------
# 2) PDB -> sequence + torsion features
# -----------------------------
AA3_TO_1 = {k.upper(): v for k, v in protein_letters_3to1.items()}
AA1 = "ACDEFGHIKLMNPQRSTVWY"
AA_TO_ID = {a: i for i, a in enumerate(AA1)}
PAD_ID = len(AA1)      # 20
UNK_ID = len(AA1) + 1  # 21

def aa1_to_ids(seq: str) -> List[int]:
    """
    【作用】
    把氨基酸单字母序列转换为整数 token 序列，用于神经网络 embedding。

    【为什么这样做】
    神经网络不能直接处理字符，需要映射到离散 id，再进入 nn.Embedding。
    这里采用 20 个标准氨基酸 + UNK（未知氨基酸） + PAD（padding）。

    【设计取舍】
    - UNK：处理非标准氨基酸/修饰/解析失败时的稳健兜底
    - PAD：用于 batch 内统一长度，避免变长张量导致无法堆叠
    """
    ids = []
    for ch in seq:
        if ch in AA_TO_ID:
            ids.append(AA_TO_ID[ch])
        else:
            ids.append(UNK_ID)
    return ids

def parse_pdb_chain_sequence(pdb_path: str) -> Tuple[str, List[Tuple[float,float,float]]]:
    """
    【作用】
    从 PDB 文件中解析出：
    1) 氨基酸序列（单字母）
    2) 每个残基的 CA 坐标（用于构造粗粒度“二级结构 proxy”）

    【为什么只取 CA】
    你要做的是“可训练、速度快、对噪声鲁棒”的结构信号。
    CA 是蛋白/肽骨架最稳定的表示：
    - 比全原子更少缺失
    - 对 PDB 文件质量更不敏感
    - 计算角度/二面角 proxy 更简单

    【为什么只取第一条链】
    这是一个工程化默认：简单、快速。
    如果你的 receptor/peptide PDB 里包含多链，真实任务里应当指定链 ID。
    目前默认取第一条链，相当于“先跑通 pipeline”。

    【潜在问题】
    - 如果 PDB 的第一条链不是你想要的那条，会造成数据噪声
    - 解决方法：把链 ID 写进 csv，然后解析时按链选取
    """
    parser = PDBParser(QUIET=True)
    structure = parser.get_structure("x", pdb_path)
    model = next(structure.get_models())
    chain = next(model.get_chains())

    seq = []
    ca_coords = []
    for res in chain:
        if res.id[0] != " ":
            continue
        resname = str(res.resname).upper()
        if resname not in AA3_TO_1:
            continue
        aa = AA3_TO_1[resname]
        if "CA" in res:
            ca = res["CA"].get_coord()
            ca_coords.append((float(ca[0]), float(ca[1]), float(ca[2])))
            seq.append(aa)
    return "".join(seq), ca_coords

def compute_coarse_torsion_like(ca_coords: List[Tuple[float,float,float]]) -> torch.Tensor:
    """
    【作用】
    用 CA 坐标构造一个“中尺度结构 proxy”特征：每个残基输出 2 个值：
    - col0：夹角 angle(i-1, i, i+1)  （0~pi）
    - col1：伪二面角 dihedral(i-1, i, i+1, i+2)（-pi~pi）

    【为什么这样做（非常关键）】
    你想要让模型学到“二级结构/可折叠性”的 inductive bias，
    但直接预测真实 φ/ψ 需要完整 backbone 原子，PDB 里常缺失且解析成本更高。
    CA 角度 + 伪二面角是：
    - 可从 CA 直接得到
    - 对缺原子鲁棒
    - 计算速度快
    - 能提供“局部几何趋势”的监督信号

    【它不是物理严格的 φ/ψ】
    这是刻意的工程折中：先让模型学到“结构连贯性”，再逐步升级为真实 backbone/torsion。

    【输出形状】
    [L,2]，L 是残基数。L<4 时无法稳定算 dihedral，返回全 0。
    """
    """
    A cheap "secondary-ish" proxy: angles between consecutive CA vectors.
    Shape: [L, 2] where:
      col0 = angle at i using (i-1,i,i+1)
      col1 = pseudo-dihedral using (i-1,i,i+1,i+2)
    This is NOT real phi/psi, but is stable and works as a mid-scale signal.
    """
    import numpy as np

    L = len(ca_coords)
    if L < 4:
        return torch.zeros((L, 2), dtype=torch.float32)

    c = np.array(ca_coords, dtype=np.float32)

    def angle(a, b, c_):
        ba = a - b
        bc = c_ - b
        ba = ba / (np.linalg.norm(ba) + 1e-8)
        bc = bc / (np.linalg.norm(bc) + 1e-8)
        cosang = np.clip((ba * bc).sum(), -1.0, 1.0)
        return float(np.arccos(cosang))

    def dihedral(p0, p1, p2, p3):
        b0 = p1 - p0
        b1 = p2 - p1
        b2 = p3 - p2
        b1n = b1 / (np.linalg.norm(b1) + 1e-8)

        v = b0 - (b0 * b1n).sum() * b1n
        w = b2 - (b2 * b1n).sum() * b1n
        x = (v * w).sum()
        y = (np.cross(b1n, v) * w).sum()
        return float(np.arctan2(y, x))

    ang = np.zeros((L, 2), dtype=np.float32)
    for i in range(1, L - 1):
        ang[i, 0] = angle(c[i-1], c[i], c[i+1])
    for i in range(1, L - 2):
        ang[i, 1] = dihedral(c[i-1], c[i], c[i+1], c[i+2])
    return torch.from_numpy(ang)

# -----------------------------
# 3) Dataset with caching
# -----------------------------
class PDBPairsDataset(Dataset):
    def __init__(self, csv_path: str, cache_dir: str = "./cache"):
        """
        【作用】
        读取 pairs.csv，并建立：
        1) 样本列表（蛋白-肽对）
        2) by_target 索引：target_id -> 样本下标列表，用于 few-shot support sampling
        3) cache_dir：把解析后的 ids/tors 缓存成 .pt，避免每个 epoch 反复解析 PDB

        【为什么要缓存】
        PDB 解析是 I/O + Python 循环密集的慢操作。
        你的数据 9244 对，如果每轮都解析，会极其浪费时间且不稳定（文件系统抖动）。
        缓存后，训练瓶颈回到 GPU 计算（这是你想要的）。

        【为什么需要 by_target】
        你的 few-shot 机制把每个 target 看作一个 task，
        每个 batch 要从同 target 的样本里抽 K 条肽形成 prototype。
        所以必须提前建立 target->样本索引。
        """
        self.df = pd.read_csv(csv_path)
        self.cache_dir = cache_dir
        os.makedirs(cache_dir, exist_ok=True)

        # Build index by target_id for meta support sampling
        self.by_target: Dict[str, List[int]] = {}
        for i, row in self.df.iterrows():
            tid = str(row["target_id"])
            self.by_target.setdefault(tid, []).append(i)
        self.targets = list(self.by_target.keys())

    def __len__(self):
        return len(self.df)

    def _cache_path(self, pdb_path: str) -> str:
        """
    【作用】
    把一个 PDB 路径映射为缓存文件名。

    【为什么要 replace / 和 :】
    路径里有 / 会被当目录分隔符，无法作为文件名；
    : 在某些系统也不安全。
    所以统一替换成 _，得到可落地的文件名。

    【注意】
    如果两条路径在替换后恰好冲突，会覆盖缓存。
    在你这种固定目录结构里基本不会发生；更严谨可以 hash(path)。
    """
        safe = pdb_path.replace("/", "_").replace(":", "_")
        return os.path.join(self.cache_dir, safe + ".pt")

    def _load_or_parse(self, pdb_path: str) -> Dict[str, torch.Tensor]:
        """
    【作用】
    优先读缓存；没有缓存则解析 PDB 并写入缓存。

    【返回内容】
    - ids: [L] 氨基酸 token id
    - tors: [L,2] CA-based torsion proxy

    【为什么返回 dict 而不是 tuple】
    语义更清晰：后续扩展更多特征（比如 pocket、接触图）时更容易兼容。
    """
        cpath = self._cache_path(pdb_path)
        if os.path.exists(cpath):
            return torch.load(cpath, map_location="cpu")

        seq, ca = parse_pdb_chain_sequence(pdb_path)
        ids = torch.tensor(aa1_to_ids(seq), dtype=torch.long)
        tors = compute_coarse_torsion_like(ca)  # [L,2]
        out = {"ids": ids, "tors": tors}
        torch.save(out, cpath)
        return out

    def __getitem__(self, idx: int):
        """
    【作用】
    返回一个样本：同一个 target 下的一对 protein + peptide。

    【为什么同时返回 protein 与 peptide】
    你的模型是 target-conditioned（global diffusion 需要 protein embedding），
    所以每条训练样本必须包含 protein（条件）和 peptide（生成目标）。

    【为什么不在这里 padding】
    padding 是 batch-level 的操作，放在 collate_fn 才能一次性做，
    也避免在 Dataset 内硬编码最大长度。
    """
        row = self.df.iloc[idx]
        tid = str(row["target_id"])
        prot = self._load_or_parse(str(row["protein_pdb"]))
        pep = self._load_or_parse(str(row["peptide_pdb"]))
        return {
            "target_id": tid,
            "protein_ids": prot["ids"],
            "protein_tors": prot["tors"],
            "peptide_ids": pep["ids"],
            "peptide_tors": pep["tors"],
        }

def pad_1d(x: torch.Tensor, L: int, pad_val: int) -> torch.Tensor:
    """
    【作用】
    把变长 token 序列 padding 或截断到固定长度 L。

    【为什么必须固定长度】
    Transformer / batch 训练需要张量可堆叠 [B,L]。
    截断也是一种现实折中：蛋白太长会爆显存。

    【潜在改进】
    对 protein 可以用滑窗/选择口袋残基，而不是硬截断前 1024。
    """
    if x.size(0) >= L:
        return x[:L]
    pad = torch.full((L - x.size(0),), pad_val, dtype=x.dtype)
    return torch.cat([x, pad], dim=0)

def pad_2d(x: torch.Tensor, L: int) -> torch.Tensor:
    if x.size(0) >= L:
        return x[:L]
    pad = torch.zeros((L - x.size(0), x.size(1)), dtype=x.dtype)
    return torch.cat([x, pad], dim=0)

def collate_fn(batch: List[Dict], max_prot_len: int = 1024, max_pep_len: int = 128):
    """
    【作用】
    把一个 batch 的样本对齐成统一张量：
    - protein_ids: [B, Lp]
    - protein_tors: [B, Lp, 2]
    - protein_mask: [B, Lp]
    - peptide_ids: [B, Lq]
    - peptide_tors: [B, Lq, 2]
    - peptide_mask: [B, Lq]

    【为什么需要 mask】
    Transformer 需要知道 padding 位置，不然会把 PAD 当成有效 token 学进去。
    loss 也需要 mask 来忽略 padding 的误差。

    【为什么 torsion 也 pad】
    torsion 是 per-residue 特征，必须与 token 长度对齐，否则无法相加/拼接。
    """
    # Pad sequences
    tids = [b["target_id"] for b in batch]

    prot_ids = torch.stack([pad_1d(b["protein_ids"], max_prot_len, PAD_ID) for b in batch], dim=0)
    prot_mask = (prot_ids != PAD_ID).float()

    pep_ids = torch.stack([pad_1d(b["peptide_ids"], max_pep_len, PAD_ID) for b in batch], dim=0)
    pep_mask = (pep_ids != PAD_ID).float()

    prot_tors = torch.stack([pad_2d(b["protein_tors"], max_prot_len) for b in batch], dim=0)
    pep_tors = torch.stack([pad_2d(b["peptide_tors"], max_pep_len) for b in batch], dim=0)

    return {
        "target_id": tids,
        "protein_ids": prot_ids,
        "protein_mask": prot_mask,
        "protein_tors": prot_tors,
        "peptide_ids": pep_ids,
        "peptide_mask": pep_mask,
        "peptide_tors": pep_tors,
    }

# -----------------------------
# 4) Diffusion schedules
# -----------------------------
@dataclass
class DiffusionSchedule:
    """
    【作用】
    构造扩散模型的噪声日程（beta schedule）：
    - betas: 每一步加噪强度
    - alphas: 1 - beta
    - alphas_bar: 累乘，用于 x_t = sqrt(abar)*x0 + sqrt(1-abar)*eps

    【为什么用线性 beta】
    线性 schedule 是最常见、最稳定的 baseline。
    你当前目标是“先跑通 + 稳定训练”，不是追求最 SOTA 的 schedule。
    后续可换 cosine schedule，一般采样质量会更好。

    【为什么要预计算 alphas_bar】
    训练中每一步都要用 abar(t)，预计算能减少 runtime 开销。
    """
    T: int = 200
    beta_start: float = 1e-4
    beta_end: float = 0.02

    def __post_init__(self):
        betas = torch.linspace(self.beta_start, self.beta_end, self.T)
        alphas = 1.0 - betas
        abar = torch.cumprod(alphas, dim=0)
        self.betas = betas
        self.alphas = alphas
        self.alphas_bar = abar

# -----------------------------
# 5) Core blocks
# -----------------------------
class SinusoidalTimeEmbedding(nn.Module):
    """
    【作用】
    把扩散步数 t 编码成向量，给 score network/denoiser 使用。

    【为什么不用 learnable embedding】
    正弦时间编码是扩散与 Transformer 中很常用的稳健做法：
    - 能外推到没见过的 t（理论上）
    - 不需要额外参数
    - 对训练更稳定

    【为什么要 time embedding】
    扩散模型必须知道当前噪声强度（t），否则无法判断该去噪到什么程度。
    """
    def __init__(self, dim: int):
        super().__init__()
        self.dim = dim

    def forward(self, t: torch.Tensor):
        # t: [B] in [0, T)
        half = self.dim // 2
        freqs = torch.exp(-math.log(10000) * torch.arange(0, half, device=t.device).float() / half)
        args = t.float().unsqueeze(1) * freqs.unsqueeze(0)
        emb = torch.cat([torch.sin(args), torch.cos(args)], dim=1)
        if self.dim % 2 == 1:
            emb = F.pad(emb, (0, 1))
        return emb

class TinyTransformerEncoder(nn.Module):
    """
    【作用】
    一个轻量 Transformer encoder 模块，作为蛋白编码器/去噪网络骨干。

    【为什么用 Transformer】
    多肽序列和蛋白序列都存在长程依赖：
    - motif 与 motif 的远程相互关系
    - 结构片段的全局一致性
    Transformer 在序列建模上最通用、实现简单。

    【为什么 batch_first=True】
    让输入形状是 [B,L,D]，与我们整个代码的张量布局一致，减少转置。
    """
    def __init__(self, d_model: int, nhead: int, nlayers: int, dim_ff: int, dropout: float = 0.1):
        super().__init__()
        layer = nn.TransformerEncoderLayer(
            d_model=d_model, nhead=nhead, dim_feedforward=dim_ff,
            dropout=dropout, batch_first=True, activation="gelu", norm_first=True
        )
        self.enc = nn.TransformerEncoder(layer, num_layers=nlayers)

    def forward(self, x, src_key_padding_mask: Optional[torch.Tensor] = None):
        return self.enc(x, src_key_padding_mask=src_key_padding_mask)

# -----------------------------
# 6) MSADiff Generator
#    - Three-scale diffusion with hierarchical noise coupling
#    - Meta-conditioned prototype (few-shot)
# -----------------------------
class MSADiffGenerator(nn.Module):
    """
    【整体目标】
    生成 target-conditioned peptide：给定蛋白条件 + few-shot prototype，
    生成一个在序列语法、结构可行性、靶向性上都更合理的多肽分布。

    【三尺度扩散】
    1) Local diffusion：在 peptide token embedding 上扩散 -> 强化局部语法/motif
    2) Secondary diffusion：在 torsion proxy latent 上扩散 -> 强化结构可行性
    3) Global diffusion：在 peptide latent 上扩散，并注入 protein+meta+sec condition -> 强化靶向性

    【Hierarchical noise coupling】
    - local_summary 调制 secondary
    - sec_summary 调制 global
    目的：让高层目标（靶向）不能随便破坏低层先验（语法/结构），尤其在 few-shot 下。

    【Meta-conditioned few-shot】
    把同一 target 下的 K-shot support peptides 压缩为 prototype z_meta，
    作为额外条件注入 global diffusion，提高新 target 的泛化能力。
    """
    def __init__(self, vocab_size: int, d_model: int = 256):
        super().__init__()
        self.vocab_size = vocab_size
        self.d_model = d_model

        self.token_emb = nn.Embedding(vocab_size, d_model)
        self.tors_proj = nn.Linear(2, d_model)

        # protein encoder (global condition)
        self.prot_enc = TinyTransformerEncoder(d_model, nhead=8, nlayers=4, dim_ff=1024)

        # time embedding
        self.t_emb = SinusoidalTimeEmbedding(d_model)
        self.t_mlp = nn.Sequential(nn.Linear(d_model, d_model), nn.GELU(), nn.Linear(d_model, d_model))

        # Local diffusion score net
        self.local_enc = TinyTransformerEncoder(d_model, nhead=8, nlayers=4, dim_ff=1024)

        # Secondary diffusion score net (takes torsion latent + coupled local)
        self.sec_enc = TinyTransformerEncoder(d_model, nhead=8, nlayers=3, dim_ff=1024)

        # Global diffusion score net (takes peptide latent + coupled sec + protein cond + meta prototype)
        self.glob_enc = TinyTransformerEncoder(d_model, nhead=8, nlayers=4, dim_ff=1024)

        # Output heads:
        self.local_to_logits = nn.Linear(d_model, vocab_size)   # predict peptide token logits
        self.sec_to_tors = nn.Linear(d_model, 2)                # predict torsion proxy
        self.glob_to_lat = nn.Linear(d_model, d_model)          # predict denoised latent

        # Condition fusion
        self.cond_fuse = nn.Sequential(
            nn.Linear(d_model * 3, d_model),
            nn.GELU(),
            nn.Linear(d_model, d_model),
        )

    def encode_protein(self, protein_ids, protein_tors, protein_mask):
        """
    【作用】
    把蛋白序列（token）+ 蛋白 torsion proxy 编码成：
    - h: [B,Lp,D] per-residue 表示
    - pooled: [B,D] 全局条件向量（用于条件注入）

    【为什么把 token_emb 和 tors_proj 相加】
    token_emb 提供“序列身份”，tors_proj 提供“几何趋势”。
    相加相当于把结构信息当作一种“额外通道”的 residue embedding。

    【为什么 pooled 用 mask 平均】
    需要把变长蛋白压缩成固定维度条件，最简单稳健的是 masked mean pooling。
    比取 CLS 更稳定（你没有专门训练 CLS token），比 max pooling 更不平滑。
    """
        # protein_ids: [B, Lp]
        # protein_tors: [B, Lp, 2]
        x = self.token_emb(protein_ids) + self.tors_proj(protein_tors)
        key_padding = (protein_mask == 0)  # True means pad for Transformer
        h = self.prot_enc(x, src_key_padding_mask=key_padding)
        # pooled condition
        pooled = (h * protein_mask.unsqueeze(-1)).sum(dim=1) / (protein_mask.sum(dim=1, keepdim=True) + 1e-8)
        return h, pooled

    def build_meta_prototype(self, support_pep_ids, support_mask):
        """
    【作用】
    从 K-shot 支持肽生成 prototype z_meta: [B,D]。

    【为什么 mean-pool】
    这里用最稳健的聚合策略：对每条 support 肽做 masked mean pooling，
    再对 K 条肽取平均，得到“该 target 下可行肽的平均风格”。

    【为什么这能叫 few-shot（而不是‘小数据跑得动’）】
    因为模型显式地把每个 target 当作一个 task，
    support set -> z_meta 是 task-specific latent condition。
    这就是 meta-learning / few-shot learning 的典型形式之一。

    【可扩展】
    你后续可以把 mean 换成 attention pooling，让模型学会从 support 中挑信息。
    """
        """
        support_pep_ids: [B, K, L]
        support_mask:    [B, K, L]
        prototype per batch element: mean-pooled embedding across K peptides and length.
        """
        B, K, L = support_pep_ids.shape
        emb = self.token_emb(support_pep_ids)  # [B,K,L,d]
        m = support_mask.unsqueeze(-1)         # [B,K,L,1]
        pooled = (emb * m).sum(dim=2) / (m.sum(dim=2) + 1e-8)  # [B,K,d]
        proto = pooled.mean(dim=1)  # [B,d]
        return proto

    def forward(self,
                t: torch.Tensor,
                # peptide ground truth (for training diffusion loss)
                peptide_ids: torch.Tensor,
                peptide_tors: torch.Tensor,
                peptide_mask: torch.Tensor,
                # protein conditions
                protein_ids: torch.Tensor,
                protein_tors: torch.Tensor,
                protein_mask: torch.Tensor,
                # meta prototype
                z_meta: torch.Tensor,
                # schedules for noise
                sched_local: DiffusionSchedule,
                sched_sec: DiffusionSchedule,
                sched_glob: DiffusionSchedule
                ):
        """
        Local diffusion：让 token embedding 去噪 -> logits 监督

        Secondary diffusion：让 torsion latent 去噪 -> torsion 监督（并被 local_summary 调制）

        Global diffusion：让 peptide latent 去噪 -> latent 回归（并注入 protein+meta+sec）

        Training forward:
        - Embed peptide tokens to continuous latent
        - Add noise at three scales
        - Predict denoised targets
        """
        B, L = peptide_ids.shape
        device = peptide_ids.device

        # time embedding
        te = self.t_mlp(self.t_emb(t))  # [B,d]
        te_seq = te.unsqueeze(1).expand(B, L, self.d_model)

        # protein enc
        prot_h, prot_pooled = self.encode_protein(protein_ids, protein_tors, protein_mask)
        prot_pooled_seq = prot_pooled.unsqueeze(1).expand(B, L, self.d_model)
        z_meta_seq = z_meta.unsqueeze(1).expand(B, L, self.d_model)

        # base peptide representations
        pep_x0 = self.token_emb(peptide_ids)  # [B,L,d]
        tors_x0 = self.tors_proj(peptide_tors)  # [B,L,d]

        # --- Local diffusion: noise on pep token embeddings ---
        abar_l = sched_local.alphas_bar[t].view(B, 1, 1).to(device)
        eps_l = torch.randn_like(pep_x0)
        pep_xt = torch.sqrt(abar_l) * pep_x0 + torch.sqrt(1.0 - abar_l) * eps_l

        # local score net
        local_in = pep_xt + te_seq
        local_h = self.local_enc(local_in, src_key_padding_mask=(peptide_mask == 0))
        local_logits = self.local_to_logits(local_h)  # [B,L,V]

        # Hierarchical noise coupling: derive a local noise summary to modulate secondary
        local_summary = (local_h * peptide_mask.unsqueeze(-1)).sum(dim=1) / (peptide_mask.sum(dim=1, keepdim=True) + 1e-8)
        local_summary_seq = local_summary.unsqueeze(1).expand(B, L, self.d_model)

        # --- Secondary diffusion: noise on torsion proxy embeddings, modulated by local ---
        abar_s = sched_sec.alphas_bar[t].view(B, 1, 1).to(device)
        eps_s = torch.randn_like(tors_x0)
        tors_xt = torch.sqrt(abar_s) * tors_x0 + torch.sqrt(1.0 - abar_s) * eps_s

        sec_in = tors_xt + 0.5 * local_summary_seq + te_seq
        sec_h = self.sec_enc(sec_in, src_key_padding_mask=(peptide_mask == 0))
        tors_pred = self.sec_to_tors(sec_h)  # [B,L,2] in original torsion space

        sec_summary = (sec_h * peptide_mask.unsqueeze(-1)).sum(dim=1) / (peptide_mask.sum(dim=1, keepdim=True) + 1e-8)
        sec_summary_seq = sec_summary.unsqueeze(1).expand(B, L, self.d_model)

        # --- Global diffusion: noise on peptide latent, conditioned on protein + meta + sec ---
        abar_g = sched_glob.alphas_bar[t].view(B, 1, 1).to(device)
        eps_g = torch.randn_like(pep_x0)
        glob_xt = torch.sqrt(abar_g) * pep_x0 + torch.sqrt(1.0 - abar_g) * eps_g

        cond = self.cond_fuse(torch.cat([prot_pooled_seq, z_meta_seq, sec_summary_seq], dim=-1))
        glob_in = glob_xt + cond + te_seq
        glob_h = self.glob_enc(glob_in, src_key_padding_mask=(peptide_mask == 0))
        pep_lat_pred = self.glob_to_lat(glob_h)  # predict x0-like latent

        # losses returned to trainer
        return {
            "local_logits": local_logits,
            "tors_pred": tors_pred,
            "pep_lat_pred": pep_lat_pred,
            "pep_x0": pep_x0,
            "eps_l": eps_l,
            "eps_s": eps_s,
            "eps_g": eps_g,
            "pep_xt": pep_xt,
            "tors_xt": tors_xt,
            "glob_xt": glob_xt,
            "prot_pooled": prot_pooled,
            "local_summary": local_summary,
            "sec_summary": sec_summary,
        }

# -----------------------------
# 7) Multi-scale Discriminator (3 heads)
# -----------------------------
class MultiScaleDiscriminator(nn.Module):
    """
    【作用】
    给生成器提供 adversarial regularization（对抗正则），但不替代扩散的似然目标。

    【为什么不是简单真假二分类】
    靶向多肽生成需要同时约束：
    - motif realism（局部统计/语法）
    - foldability proxy（结构可行性）
    - binding compatibility（与蛋白条件的匹配）
    所以采用三头输出，对不同 inductive bias 分别施加压力。

    【为什么 bind_head 用 pooled * prot_pooled】
    这是一个轻量的“互作特征”：
    element-wise product 相当于一个简化的双线性匹配，
    比简单拼接更强调“同维度对齐的互补性”。
    """
    def __init__(self, d_model: int = 256):
        super().__init__()
        self.backbone = TinyTransformerEncoder(d_model, nhead=8, nlayers=3, dim_ff=1024)
        self.pool = nn.Sequential(nn.Linear(d_model, d_model), nn.GELU(), nn.Linear(d_model, d_model))

        # heads:
        self.motif_head = nn.Linear(d_model, 1)    # local realism
        self.fold_head = nn.Linear(d_model, 1)     # foldability proxy
        self.bind_head = nn.Linear(d_model, 1)     # binding compatibility

    def forward(self, pep_lat: torch.Tensor, mask: torch.Tensor, prot_pooled: torch.Tensor):
        """
        pep_lat: [B,L,d]
        mask: [B,L]
        prot_pooled: [B,d]
        """
        h = self.backbone(pep_lat, src_key_padding_mask=(mask == 0))
        pooled = (h * mask.unsqueeze(-1)).sum(dim=1) / (mask.sum(dim=1, keepdim=True) + 1e-8)
        pooled = self.pool(pooled)

        # binding head sees protein condition by dot-like fusion
        bind_feat = pooled * prot_pooled

        return {
            "motif": self.motif_head(pooled),
            "fold": self.fold_head(pooled),
            "bind": self.bind_head(bind_feat),
        }

# -----------------------------
# 8) Support sampler for meta-conditioning
# -----------------------------
def sample_support(dataset: PDBPairsDataset, target_ids: List[str], K: int, max_pep_len: int) -> Tuple[torch.Tensor, torch.Tensor]:
    """
    【作用】
    对 batch 中每个 target_id，从 dataset.by_target[tid] 中随机抽 K 条 peptide，
    作为该 target 的 support set，用于构建 z_meta。

    【为什么要随机抽】
    - 提升鲁棒性：避免每次都看到同一组 support
    - 起到类似 data augmentation 的效果
    - 让 prototype 更接近“该 target 的分布均值”，而不是固定几个样本的偏差

    【为什么要 pad】
    K 条支持肽要堆叠成 [B,K,L] 的张量，必须统一长度。
    """
    """
    For each batch element (target_id), sample K peptide sequences from dataset.by_target[tid].
    Returns:
      support_ids: [B,K,L]
      support_mask:[B,K,L]
    """
    sup_ids = []
    sup_mask = []
    for tid in target_ids:
        idxs = dataset.by_target[tid]
        chosen = [random.choice(idxs) for _ in range(K)]
        peps = []
        masks = []
        for ci in chosen:
            item = dataset[ci]
            ids = item["peptide_ids"]
            ids = pad_1d(ids, max_pep_len, PAD_ID)
            m = (ids != PAD_ID).long()
            peps.append(ids)
            masks.append(m)
        sup_ids.append(torch.stack(peps, dim=0))
        sup_mask.append(torch.stack(masks, dim=0))
    return torch.stack(sup_ids, dim=0), torch.stack(sup_mask, dim=0)

# -----------------------------
# 9) Losses
# -----------------------------
def diffusion_losses(out: Dict, batch: Dict, vocab_size: int):
    """
    【作用】
    计算三部分 diffusion 主干损失：
    1) local CE：监督 token logits 重建 -> 强化局部语法
    2) torsion MSE：监督结构 proxy -> 强化中尺度可折叠性趋势
    3) latent MSE：监督 global latent 回归 -> 强化整体分布与条件一致性

    【为什么 local 用 CE】
    token 是离散分类问题，CE 最自然也最稳定。

    【为什么 torsion/latent 用 MSE】
    torsion proxy 和 embedding latent 是连续值，
    MSE 对回归去噪目标最稳定，梯度也平滑。

    【mask 的意义】
    padding 部分不能参与 loss，否则模型会学会预测 PAD 的结构/latent，污染训练。
    """
    """
    - local: cross-entropy token reconstruction
    - secondary: MSE torsion proxy regression
    - global: MSE latent x0 regression
    """
    pep_ids = batch["peptide_ids"]
    pep_mask = batch["peptide_mask"]
    pep_tors = batch["peptide_tors"]

    # local CE
    logits = out["local_logits"]  # [B,L,V]
    B, L, V = logits.shape
    loss_ce = F.cross_entropy(
        logits.view(B * L, V),
        pep_ids.view(B * L),
        ignore_index=PAD_ID
    )

    # secondary torsion regression (mask)
    tors_pred = out["tors_pred"]
    m = pep_mask.unsqueeze(-1)
    loss_tors = (((tors_pred - pep_tors) ** 2) * m).sum() / (m.sum() + 1e-8)

    # global latent regression (mask)
    pep_lat_pred = out["pep_lat_pred"]
    pep_x0 = out["pep_x0"]
    m2 = pep_mask.unsqueeze(-1)
    loss_lat = (((pep_lat_pred - pep_x0) ** 2) * m2).sum() / (m2.sum() + 1e-8)

    return loss_ce, loss_tors, loss_lat

def gan_losses(d_real: Dict, d_fake: Dict):
    """
    【作用】
    计算对抗损失（hinge GAN），并在三头上求和。

    【为什么用 hinge loss】
    hinge GAN 在实践中比 BCE 更稳定，梯度更健康，尤其在 Transformer + GAN 时。

    【为什么三头求和】
    把 motif/fold/bind 三类约束同时施加，避免只优化其中一项造成偏科。
    """
    """
    Hinge loss, 3 heads summed.
    """
    def d_hinge(real_logits, fake_logits):
        return (F.relu(1.0 - real_logits).mean() + F.relu(1.0 + fake_logits).mean())

    def g_hinge(fake_logits):
        return (-fake_logits.mean())

    d_loss = (
        d_hinge(d_real["motif"], d_fake["motif"]) +
        d_hinge(d_real["fold"], d_fake["fold"]) +
        d_hinge(d_real["bind"], d_fake["bind"])
    )
    g_loss = (
        g_hinge(d_fake["motif"]) +
        g_hinge(d_fake["fold"]) +
        g_hinge(d_fake["bind"])
    )
    return d_loss, g_loss

# -----------------------------
# 10) Trainer
# -----------------------------
def train(args):
    set_seed(args.seed)
    device = torch.device("cuda" if torch.cuda.is_available() and not args.cpu else "cpu")

    os.makedirs(args.out, exist_ok=True)
    with open(os.path.join(args.out, "config.json"), "w", encoding="utf-8") as f:
        json.dump(vars(args), f, ensure_ascii=False, indent=2)

    dataset = PDBPairsDataset(args.csv, cache_dir=args.cache)
    loader = DataLoader(
        dataset, batch_size=args.batch_size, shuffle=True, num_workers=args.num_workers,
        collate_fn=lambda b: collate_fn(b, max_prot_len=args.max_prot_len, max_pep_len=args.max_pep_len)
    )

    vocab_size = len(AA1) + 2  # PAD + UNK
    G = MSADiffGenerator(vocab_size=vocab_size, d_model=args.d_model).to(device)
    D = MultiScaleDiscriminator(d_model=args.d_model).to(device)

    opt_g = torch.optim.AdamW(G.parameters(), lr=args.lr, weight_decay=0.01)
    opt_d = torch.optim.AdamW(D.parameters(), lr=args.lr_d, weight_decay=0.01)

    sched_local = DiffusionSchedule(T=args.T)
    sched_sec   = DiffusionSchedule(T=args.T)
    sched_glob  = DiffusionSchedule(T=args.T)

    # move schedules tensors to device for fast indexing
    for s in (sched_local, sched_sec, sched_glob):
        s.betas = s.betas.to(device)
        s.alphas = s.alphas.to(device)
        s.alphas_bar = s.alphas_bar.to(device)

    step = 0
    for epoch in range(args.epochs):
        for batch in loader:
            step += 1
            # Move batch to device
            for k in ["protein_ids","protein_mask","protein_tors","peptide_ids","peptide_mask","peptide_tors"]:
                batch[k] = batch[k].to(device)

            # Sample diffusion timestep
            t = torch.randint(low=0, high=args.T, size=(batch["peptide_ids"].size(0),), device=device)

            # Meta support sampling -> z_meta
            with torch.no_grad():
                sup_ids, sup_mask = sample_support(dataset, batch["target_id"], K=args.K, max_pep_len=args.max_pep_len)
                sup_ids = sup_ids.to(device)
                sup_mask = sup_mask.to(device)

            z_meta = G.build_meta_prototype(sup_ids, sup_mask)  # [B,d]

            # ------------------
            # (A) Generator forward (diffusion)
            # ------------------
            out = G(
                t=t,
                peptide_ids=batch["peptide_ids"],
                peptide_tors=batch["peptide_tors"],
                peptide_mask=batch["peptide_mask"],
                protein_ids=batch["protein_ids"],
                protein_tors=batch["protein_tors"],
                protein_mask=batch["protein_mask"],
                z_meta=z_meta,
                sched_local=sched_local,
                sched_sec=sched_sec,
                sched_glob=sched_glob
            )

            loss_ce, loss_tors, loss_lat = diffusion_losses(out, batch, vocab_size=vocab_size)
            loss_diff = loss_ce + args.w_tors * loss_tors + args.w_lat * loss_lat

            # ------------------
            # (B) GAN part: build "fake peptide latent"
            #     We use pep_lat_pred as generator output proxy.
            # ------------------
            pep_real_lat = out["pep_x0"].detach()
            pep_fake_lat = out["pep_lat_pred"]

            # Train Discriminator
            if step % args.d_steps_per_g == 0:
                D.train()
                opt_d.zero_grad(set_to_none=True)
                d_real = D(pep_real_lat, batch["peptide_mask"], out["prot_pooled"].detach())
                d_fake = D(pep_fake_lat.detach(), batch["peptide_mask"], out["prot_pooled"].detach())
                d_loss, _ = gan_losses(d_real, d_fake)
                d_loss.backward()
                nn.utils.clip_grad_norm_(D.parameters(), args.grad_clip)
                opt_d.step()
            else:
                d_loss = torch.tensor(0.0, device=device)

            # Train Generator (diffusion + adv regularizer)
            G.train()
            opt_g.zero_grad(set_to_none=True)
            d_fake_for_g = D(pep_fake_lat, batch["peptide_mask"], out["prot_pooled"].detach())
            _, g_adv = gan_losses(
                {"motif": torch.zeros_like(d_fake_for_g["motif"]),
                 "fold":  torch.zeros_like(d_fake_for_g["fold"]),
                 "bind":  torch.zeros_like(d_fake_for_g["bind"])},
                d_fake_for_g
            )
            loss_g = loss_diff + args.lambda_adv * g_adv
            loss_g.backward()
            nn.utils.clip_grad_norm_(G.parameters(), args.grad_clip)
            opt_g.step()

            # Logging
            if step % args.log_every == 0:
                msg = {
                    "epoch": epoch,
                    "step": step,
                    "loss_g": float(loss_g.item()),
                    "loss_diff": float(loss_diff.item()),
                    "loss_ce": float(loss_ce.item()),
                    "loss_tors": float(loss_tors.item()),
                    "loss_lat": float(loss_lat.item()),
                    "d_loss": float(d_loss.item()) if isinstance(d_loss, torch.Tensor) else float(d_loss),
                    "g_adv": float(g_adv.item()),
                }
                print(json.dumps(msg, ensure_ascii=False))
                with open(os.path.join(args.out, "train_log.jsonl"), "a", encoding="utf-8") as f:
                    f.write(json.dumps(msg, ensure_ascii=False) + "\n")

            # Checkpoint
            if step % args.ckpt_every == 0:
                ckpt = {
                    "G": G.state_dict(),
                    "D": D.state_dict(),
                    "opt_g": opt_g.state_dict(),
                    "opt_d": opt_d.state_dict(),
                    "step": step,
                    "epoch": epoch,
                }
                torch.save(ckpt, os.path.join(args.out, f"ckpt_step{step}.pt"))

    print(f"Done. Logs & checkpoints in: {args.out}")


def build_argparser():
    p = argparse.ArgumentParser()
    p.add_argument("--csv", type=str, default='/root/autodl-tmp/TargetRFdiffusion/pairs.csv', help="pairs.csv with target_id, protein_pdb, peptide_pdb")
    p.add_argument("--out", type=str, default="/root/autodl-tmp/TargetRFdiffusion/train_model_out")
    p.add_argument("--cache", type=str, default="/root/autodl-tmp/tmp")

    p.add_argument("--epochs", type=int, default=30)
    p.add_argument("--batch_size", type=int, default=8)
    p.add_argument("--num_workers", type=int, default=2)
    p.add_argument("--seed", type=int, default=42)
    p.add_argument("--cpu", action="store_true")

    p.add_argument("--max_prot_len", type=int, default=1024)
    p.add_argument("--max_pep_len", type=int, default=30)

    # Diffusion
    p.add_argument("--T", type=int, default=200)

    # Meta-conditioning
    p.add_argument("--K", type=int, default=4, help="K-shot support peptides per target in each batch")

    # Model
    p.add_argument("--d_model", type=int, default=256)

    # Optim
    p.add_argument("--lr", type=float, default=2e-4)
    p.add_argument("--lr_d", type=float, default=2e-4)
    p.add_argument("--grad_clip", type=float, default=1.0)

    # Loss weights
    p.add_argument("--w_tors", type=float, default=1.0)
    p.add_argument("--w_lat", type=float, default=1.0)
    p.add_argument("--lambda_adv", type=float, default=0.2)

    # GAN schedule
    p.add_argument("--d_steps_per_g", type=int, default=1)

    # Logging
    p.add_argument("--log_every", type=int, default=50)
    p.add_argument("--ckpt_every", type=int, default=500)

    return p

if __name__ == "__main__":
    args = build_argparser().parse_args()
    train(args)


'''

python /root/autodl-tmp/TargetRFdiffusion/train_msadiff.py

'''