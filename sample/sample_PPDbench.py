import os
import math
import json
import argparse
import random
from typing import List, Tuple, Optional, Dict

import torch
import torch.nn as nn
import torch.nn.functional as F

from Bio.PDB import PDBParser, PDBIO
from Bio.Data.IUPACData import protein_letters_3to1

# progress bar
try:
    from tqdm import tqdm
except Exception:
    tqdm = None

# ---------- Optional deps ----------
PB_OK = True
try:
    import PeptideBuilder
except Exception:
    PB_OK = False

OPENMM_OK = True
try:
    from openmm import app, unit, Platform
    import openmm as mm
except Exception:
    OPENMM_OK = False


# =========================
# 0) Constants / AA vocab
# =========================
AA3_TO_1 = {k.upper(): v for k, v in protein_letters_3to1.items()}
AA1 = "ACDEFGHIKLMNPQRSTVWY"
AA_TO_ID = {a: i for i, a in enumerate(AA1)}
ID_TO_AA = {i: a for a, i in AA_TO_ID.items()}
PAD_ID = len(AA1)      # 20
UNK_ID = len(AA1) + 1  # 21
VOCAB_SIZE = len(AA1) + 2  # PAD + UNK

HELIX_FAVOR = set(list("AELKMQIRH"))
HELIX_BREAK = set(list("PG"))  # Pro/Gly

VALID_AA = set(AA1)
AA_REMAP = {
    "B": "N", "Z": "Q", "X": "A", "U": "C", "O": "K", "J": "L",
    "*": "A", "-": "A",
}


def sanitize_sequence(seq: str) -> str:
    s = []
    for ch in seq:
        c = ch.upper()
        if c in VALID_AA:
            s.append(c)
        elif c in AA_REMAP:
            s.append(AA_REMAP[c])
        else:
            s.append("A")
    return "".join(s)


def set_seed(seed: int):
    random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)


def aa1_to_ids(seq: str) -> List[int]:
    return [AA_TO_ID.get(ch, UNK_ID) for ch in seq]


def ids_to_aa1(ids: List[int]) -> str:
    out = []
    for i in ids:
        if i in ID_TO_AA:
            out.append(ID_TO_AA[i])
        elif i == PAD_ID:
            break
        else:
            out.append("X")
    return "".join(out)


# =========================
# 1) PDB -> sequence + CA coords + torsion proxy
# =========================
def parse_pdb_chain_sequence(pdb_path: str) -> Tuple[str, List[Tuple[float, float, float]]]:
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


def compute_coarse_torsion_like(ca_coords: List[Tuple[float, float, float]]) -> torch.Tensor:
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
        ang[i, 0] = angle(c[i - 1], c[i], c[i + 1])
    for i in range(1, L - 2):
        ang[i, 1] = dihedral(c[i - 1], c[i], c[i + 1], c[i + 2])
    return torch.from_numpy(ang)


def pad_1d(x: torch.Tensor, L: int, pad_val: int) -> torch.Tensor:
    if x.size(0) >= L:
        return x[:L]
    pad = torch.full((L - x.size(0),), pad_val, dtype=x.dtype)
    return torch.cat([x, pad], dim=0)


def pad_2d(x: torch.Tensor, L: int) -> torch.Tensor:
    if x.size(0) >= L:
        return x[:L]
    pad = torch.zeros((L - x.size(0), x.size(1)), dtype=x.dtype)
    return torch.cat([x, pad], dim=0)


# =========================
# 2) Diffusion schedule
# =========================
class DiffusionSchedule:
    def __init__(self, T: int = 200, beta_start: float = 1e-4, beta_end: float = 0.02, device="cpu"):
        betas = torch.linspace(beta_start, beta_end, T, device=device)
        alphas = 1.0 - betas
        abar = torch.cumprod(alphas, dim=0)
        self.T = T
        self.betas = betas
        self.alphas = alphas
        self.alphas_bar = abar


# =========================
# 3) Model blocks
# =========================
class SinusoidalTimeEmbedding(nn.Module):
    def __init__(self, dim: int):
        super().__init__()
        self.dim = dim

    def forward(self, t: torch.Tensor):
        half = self.dim // 2
        freqs = torch.exp(-math.log(10000) * torch.arange(0, half, device=t.device).float() / half)
        args = t.float().unsqueeze(1) * freqs.unsqueeze(0)
        emb = torch.cat([torch.sin(args), torch.cos(args)], dim=1)
        if self.dim % 2 == 1:
            emb = F.pad(emb, (0, 1))
        return emb


class TinyTransformerEncoder(nn.Module):
    def __init__(self, d_model: int, nhead: int, nlayers: int, dim_ff: int, dropout: float = 0.1):
        super().__init__()
        layer = nn.TransformerEncoderLayer(
            d_model=d_model, nhead=nhead, dim_feedforward=dim_ff,
            dropout=dropout, batch_first=True, activation="gelu", norm_first=True
        )
        self.enc = nn.TransformerEncoder(layer, num_layers=nlayers)

    def forward(self, x, src_key_padding_mask: Optional[torch.Tensor] = None):
        return self.enc(x, src_key_padding_mask=src_key_padding_mask)


class MSADiffGenerator(nn.Module):
    def __init__(self, vocab_size: int, d_model: int = 256):
        super().__init__()
        self.vocab_size = vocab_size
        self.d_model = d_model

        self.token_emb = nn.Embedding(vocab_size, d_model)
        self.tors_proj = nn.Linear(2, d_model)

        self.prot_enc = TinyTransformerEncoder(d_model, nhead=8, nlayers=4, dim_ff=1024)

        self.t_emb = SinusoidalTimeEmbedding(d_model)
        self.t_mlp = nn.Sequential(nn.Linear(d_model, d_model), nn.GELU(), nn.Linear(d_model, d_model))

        self.local_enc = TinyTransformerEncoder(d_model, nhead=8, nlayers=4, dim_ff=1024)
        self.sec_enc = TinyTransformerEncoder(d_model, nhead=8, nlayers=3, dim_ff=1024)
        self.glob_enc = TinyTransformerEncoder(d_model, nhead=8, nlayers=4, dim_ff=1024)

        self.local_to_logits = nn.Linear(d_model, vocab_size)
        self.sec_to_tors = nn.Linear(d_model, 2)
        self.glob_to_lat = nn.Linear(d_model, d_model)

        self.cond_fuse = nn.Sequential(
            nn.Linear(d_model * 3, d_model),
            nn.GELU(),
            nn.Linear(d_model, d_model),
        )

    def encode_protein(self, protein_ids, protein_tors, protein_mask):
        x = self.token_emb(protein_ids) + self.tors_proj(protein_tors)
        key_padding = (protein_mask == 0)
        h = self.prot_enc(x, src_key_padding_mask=key_padding)
        pooled = (h * protein_mask.unsqueeze(-1)).sum(dim=1) / (protein_mask.sum(dim=1, keepdim=True) + 1e-8)
        return h, pooled

    def build_meta_prototype(self, support_pep_ids, support_mask):
        B, K, L = support_pep_ids.shape
        emb = self.token_emb(support_pep_ids)
        m = support_mask.unsqueeze(-1)
        pooled = (emb * m).sum(dim=2) / (m.sum(dim=2) + 1e-8)
        proto = pooled.mean(dim=1)
        return proto

    @torch.no_grad()
    def predict_local_logits(self, pep_lat: torch.Tensor, t: torch.Tensor, pep_mask: torch.Tensor):
        B, L, _ = pep_lat.shape
        te = self.t_mlp(self.t_emb(t))
        te_seq = te.unsqueeze(1).expand(B, L, self.d_model)
        local_in = pep_lat + te_seq
        local_h = self.local_enc(local_in, src_key_padding_mask=(pep_mask == 0))
        logits = self.local_to_logits(local_h)
        summary = (local_h * pep_mask.unsqueeze(-1)).sum(dim=1) / (pep_mask.sum(dim=1, keepdim=True) + 1e-8)
        return logits, summary

    @torch.no_grad()
    def predict_secondary_tors(self, tors_lat: torch.Tensor, t: torch.Tensor, pep_mask: torch.Tensor, local_summary: torch.Tensor):
        B, L, _ = tors_lat.shape
        te = self.t_mlp(self.t_emb(t))
        te_seq = te.unsqueeze(1).expand(B, L, self.d_model)
        local_summary_seq = local_summary.unsqueeze(1).expand(B, L, self.d_model)
        sec_in = tors_lat + 0.5 * local_summary_seq + te_seq
        sec_h = self.sec_enc(sec_in, src_key_padding_mask=(pep_mask == 0))
        tors_pred = self.sec_to_tors(sec_h)
        sec_summary = (sec_h * pep_mask.unsqueeze(-1)).sum(dim=1) / (pep_mask.sum(dim=1, keepdim=True) + 1e-8)
        return tors_pred, sec_summary

    @torch.no_grad()
    def predict_global_x0(
        self, glob_xt: torch.Tensor, t: torch.Tensor, pep_mask: torch.Tensor,
        prot_pooled: torch.Tensor, z_meta: torch.Tensor, sec_summary: torch.Tensor
    ):
        B, L, _ = glob_xt.shape
        te = self.t_mlp(self.t_emb(t))
        te_seq = te.unsqueeze(1).expand(B, L, self.d_model)

        prot_pooled_seq = prot_pooled.unsqueeze(1).expand(B, L, self.d_model)
        z_meta_seq = z_meta.unsqueeze(1).expand(B, L, self.d_model)
        sec_summary_seq = sec_summary.unsqueeze(1).expand(B, L, self.d_model)

        cond = self.cond_fuse(torch.cat([prot_pooled_seq, z_meta_seq, sec_summary_seq], dim=-1))
        glob_in = glob_xt + cond + te_seq
        glob_h = self.glob_enc(glob_in, src_key_padding_mask=(pep_mask == 0))
        x0_pred = self.glob_to_lat(glob_h)
        return x0_pred


class MultiScaleDiscriminator(nn.Module):
    def __init__(self, d_model: int = 256):
        super().__init__()
        self.backbone = TinyTransformerEncoder(d_model, nhead=8, nlayers=3, dim_ff=1024)
        self.pool = nn.Sequential(nn.Linear(d_model, d_model), nn.GELU(), nn.Linear(d_model, d_model))
        self.motif_head = nn.Linear(d_model, 1)
        self.fold_head = nn.Linear(d_model, 1)
        self.bind_head = nn.Linear(d_model, 1)

    def forward(self, pep_lat: torch.Tensor, mask: torch.Tensor, prot_pooled: torch.Tensor):
        h = self.backbone(pep_lat, src_key_padding_mask=(mask == 0))
        pooled = (h * mask.unsqueeze(-1)).sum(dim=1) / (mask.sum(dim=1, keepdim=True) + 1e-8)
        pooled = self.pool(pooled)
        bind_feat = pooled * prot_pooled
        return {
            "motif": self.motif_head(pooled),
            "fold": self.fold_head(pooled),
            "bind": self.bind_head(bind_feat),
        }


# =========================
# 4) Reverse diffusion sampler
# =========================
@torch.no_grad()
def ddpm_sample_global_latent(
    G: MSADiffGenerator,
    sched: DiffusionSchedule,
    prot_pooled: torch.Tensor,
    z_meta: torch.Tensor,
    pep_mask: torch.Tensor,
    sec_summary: torch.Tensor,
    guidance_scale: float = 0.0,
) -> torch.Tensor:
    device = prot_pooled.device
    B, L = pep_mask.shape
    d = G.d_model
    x = torch.randn((B, L, d), device=device)

    for ti in reversed(range(sched.T)):
        t = torch.full((B,), ti, device=device, dtype=torch.long)
        x0_c = G.predict_global_x0(x, t, pep_mask, prot_pooled, z_meta, sec_summary)

        if guidance_scale > 0.0:
            x0_u = G.predict_global_x0(
                x, t, pep_mask,
                prot_pooled=torch.zeros_like(prot_pooled),
                z_meta=torch.zeros_like(z_meta),
                sec_summary=torch.zeros_like(sec_summary),
            )
            x0 = x0_u + guidance_scale * (x0_c - x0_u)
        else:
            x0 = x0_c

        abar_t = sched.alphas_bar[ti]
        beta_t = sched.betas[ti]
        eps = (x - torch.sqrt(abar_t) * x0) / (torch.sqrt(1.0 - abar_t) + 1e-8)

        if ti == 0:
            x = x0
            break

        abar_prev = sched.alphas_bar[ti - 1]
        mean = torch.sqrt(abar_prev) * x0 + torch.sqrt(1.0 - abar_prev) * eps
        x = mean + torch.sqrt(beta_t) * torch.randn_like(x)

    return x


# =========================
# 5) From latent -> sequence + torsion
# =========================
@torch.no_grad()
def latent_to_sequence_and_torsion(
    G: MSADiffGenerator,
    pep_lat: torch.Tensor,
    pep_mask: torch.Tensor,
    topk: int = 10,
    temperature: float = 1.0,
    helix_seq_bias: float = 0.0,
) -> Tuple[str, torch.Tensor]:
    device = pep_lat.device
    B, L, _ = pep_lat.shape
    assert B == 1

    t0 = torch.zeros((B,), device=device, dtype=torch.long)
    logits, local_summary = G.predict_local_logits(pep_lat, t0, pep_mask)
    logits = logits[0] / max(temperature, 1e-6)

    if helix_seq_bias > 0.0:
        bias = torch.zeros((VOCAB_SIZE,), device=device)
        for aa, idx in AA_TO_ID.items():
            if aa in HELIX_FAVOR:
                bias[idx] += helix_seq_bias
            if aa in HELIX_BREAK:
                bias[idx] -= (2.0 * helix_seq_bias)
        logits = logits + bias.unsqueeze(0)

    ids = []
    for i in range(L):
        if pep_mask[0, i].item() < 0.5:
            ids.append(PAD_ID)
            continue
        probs = F.softmax(logits[i], dim=-1)
        if topk > 0:
            v, idx = torch.topk(probs, k=min(topk, probs.numel()))
            v = v / (v.sum() + 1e-8)
            choice = idx[torch.multinomial(v, 1).item()].item()
        else:
            choice = torch.multinomial(probs, 1).item()
        ids.append(int(choice))

    seq = sanitize_sequence(ids_to_aa1(ids))
    tors_lat0 = torch.zeros((B, L, G.d_model), device=device)
    tors_pred, _ = G.predict_secondary_tors(tors_lat0, t0, pep_mask, local_summary)
    tors_pred = tors_pred[0]
    return seq, tors_pred


# =========================
# 6) Support handling
# =========================
def _read_support_map(path: str) -> Dict:
    with open(path, "r", encoding="utf-8") as f:
        return json.load(f)


def _get_support_pdbs_for_test_id(support_map: Dict, test_id: str) -> List[str]:
    """
    兼容两种常见结构：
    1) support_map[test_id] = {"support_pdbs":[...], ...}
    2) support_map[test_id] = [...]
    """
    if test_id not in support_map:
        return []
    v = support_map[test_id]
    if isinstance(v, dict):
        if "support_pdbs" in v and isinstance(v["support_pdbs"], list):
            return v["support_pdbs"]
        if "support" in v and isinstance(v["support"], list):
            return v["support"]
    if isinstance(v, list):
        return v
    return []


def load_support_tensor(support_pdbs: List[str], K: int, max_pep_len: int, device) -> Tuple[torch.Tensor, torch.Tensor]:
    if len(support_pdbs) == 0:
        raise ValueError("No support_pdbs provided for this test protein.")
    chosen = [random.choice(support_pdbs) for _ in range(K)]
    ids_list, mask_list = [], []
    for p in chosen:
        seq, _ = parse_pdb_chain_sequence(p)
        seq = sanitize_sequence(seq)
        ids = torch.tensor(aa1_to_ids(seq), dtype=torch.long)
        ids = pad_1d(ids, max_pep_len, PAD_ID)
        mask = (ids != PAD_ID).long()
        ids_list.append(ids)
        mask_list.append(mask)
    support_ids = torch.stack(ids_list, dim=0).unsqueeze(0).to(device)
    support_mask = torch.stack(mask_list, dim=0).unsqueeze(0).to(device)
    return support_ids, support_mask


# =========================
# 7) Full-atom helix build + place near pocket + (optional) OpenMM minimize
# =========================
def _load_ca_from_pdb(pdb_path: str) -> torch.Tensor:
    coords = []
    with open(pdb_path, "r") as f:
        for line in f:
            if not line.startswith("ATOM"):
                continue
            if line[12:16].strip() != "CA":
                continue
            try:
                x = float(line[30:38])
                y = float(line[38:46])
                z = float(line[46:54])
                coords.append((x, y, z))
            except ValueError:
                continue
    if not coords:
        return torch.empty((0, 3), dtype=torch.float32)
    return torch.tensor(coords, dtype=torch.float32)


def _pocket_center_from_receptor(pdb_path: str) -> Tuple[torch.Tensor, torch.Tensor]:
    rec_ca = _load_ca_from_pdb(pdb_path)
    if rec_ca.numel() == 0:
        raise RuntimeError(f"No CA atoms found in receptor PDB: {pdb_path}")
    return rec_ca, rec_ca.mean(dim=0)


def _kabsch_align(src_ca, dst_ca):
    import numpy as np
    src = src_ca - src_ca.mean(0, keepdims=True)
    dst = dst_ca - dst_ca.mean(0, keepdims=True)
    H = src.T @ dst
    U, S, Vt = np.linalg.svd(H)
    R = Vt.T @ U.T
    if np.linalg.det(R) < 0:
        Vt[-1, :] *= -1
        R = Vt.T @ U.T
    t = dst_ca.mean(0) - R @ src_ca.mean(0)
    return R, t


def _rigid_place_near_pocket(
    peptide_ca: torch.Tensor,
    rec_ca: torch.Tensor,
    pocket_center: torch.Tensor,
    tries: int = 48,
    margin: float = 2.5,
    seed: int = 42,
) -> torch.Tensor:
    rng = random.Random(seed)
    dev = peptide_ca.device
    X = peptide_ca.detach().to(device=dev, dtype=torch.float32).clone()
    rec_ca = rec_ca.detach().to(device=dev, dtype=torch.float32)
    pocket_center = pocket_center.detach().to(device=dev, dtype=torch.float32)

    def rand_unit():
        phi = 2 * math.pi * rng.random()
        cost = 2 * rng.random() - 1
        sint = math.sqrt(1 - cost * cost)
        return torch.tensor([sint * math.cos(phi), sint * math.sin(phi), cost], device=dev, dtype=torch.float32)

    offset = 4.0 * rand_unit()
    X = X - X.mean(dim=0, keepdim=True) + (pocket_center + offset)

    best_X, best_penalty = X, float("inf")

    def random_rot_matrix():
        u1, u2, u3 = rng.random(), rng.random(), rng.random()
        theta = 2 * math.pi * u1
        phi = 2 * math.pi * u2
        z = u3
        r = math.sqrt(z)
        V = torch.tensor([math.cos(phi) * r, math.sin(phi) * r, math.sqrt(1 - z)], device=dev, dtype=torch.float32)
        H = torch.eye(3, device=dev, dtype=torch.float32) - 2 * V[:, None] @ V[None, :]
        Rz = torch.tensor(
            [
                [math.cos(theta), -math.sin(theta), 0.0],
                [math.sin(theta), math.cos(theta), 0.0],
                [0.0, 0.0, 1.0],
            ],
            device=dev,
            dtype=torch.float32,
        )
        return (Rz @ H)

    for _ in range(int(tries)):
        R = random_rot_matrix()
        Xr = (X - pocket_center) @ R.T + pocket_center
        d = torch.cdist(Xr, rec_ca)
        penalty = float((d < margin).sum()) * 10.0 + d.median().item()
        if penalty < best_penalty:
            best_penalty = penalty
            best_X = Xr
    return best_X


def _build_fullatom_peptide_helix(seq: str, phi_deg=-57.0, psi_deg=-47.0, omega_deg=180.0):
    if not PB_OK:
        raise RuntimeError("需要安装 peptidebuilder: pip install peptidebuilder")
    seq = sanitize_sequence(seq)
    struct = PeptideBuilder.initialize_res(seq[0])
    for aa in seq[1:]:
        struct = PeptideBuilder.add_residue(struct, aa, phi_deg, psi_deg, omega_deg)
    for model in struct:
        for chain in model:
            chain.id = "P"
    return struct


def _save_structure(struct, out_pdb: str):
    os.makedirs(os.path.dirname(out_pdb), exist_ok=True)
    io = PDBIO()
    io.set_structure(struct)
    io.save(out_pdb)


def _ensure_c_terminus_oxt(in_pdb: str, out_pdb: str, chain_id: str = "P"):
    import numpy as np
    import shutil
    from Bio.PDB import PDBParser
    from Bio.PDB.Atom import Atom

    parser = PDBParser(QUIET=True)
    struct = parser.get_structure("pep", in_pdb)
    model = next(struct.get_models())

    chain = None
    for ch in model:
        if ch.id == chain_id:
            chain = ch
            break
    if chain is None:
        chain = next(model.get_chains())

    residues = [r for r in chain.get_residues() if r.id[0] == " "]
    if not residues:
        shutil.copyfile(in_pdb, out_pdb)
        return

    last = residues[-1]
    atom_names = {a.get_name() for a in last.get_atoms()}
    if "OXT" in atom_names:
        shutil.copyfile(in_pdb, out_pdb)
        return

    if ("C" not in atom_names) or ("O" not in atom_names):
        shutil.copyfile(in_pdb, out_pdb)
        return

    C = last["C"].get_coord()
    O = last["O"].get_coord()
    dir_vec = C - O
    norm = np.linalg.norm(dir_vec) + 1e-8
    oxt_pos = C + (1.25 * dir_vec / norm)

    new_atom = Atom(
        name="OXT",
        coord=oxt_pos.astype(np.float32),
        bfactor=0.0,
        occupancy=1.0,
        altloc=" ",
        fullname=" OXT",
        serial_number=0,
        element="O",
    )
    last.add(new_atom)

    io = PDBIO()
    io.set_structure(struct)
    io.save(out_pdb)


def _add_alpha_phi_psi_restraints(topology, system, k_kcal_per_mol=0.2):
    PHI0 = -57.0 * math.pi / 180.0
    PSI0 = -47.0 * math.pi / 180.0
    k = k_kcal_per_mol * unit.kilocalorie_per_mole

    phi_force = mm.CustomTorsionForce("k*(1 - cos(theta - theta0))")
    phi_force.addPerTorsionParameter("k")
    phi_force.addPerTorsionParameter("theta0")

    psi_force = mm.CustomTorsionForce("k*(1 - cos(theta - theta0))")
    psi_force.addPerTorsionParameter("k")
    psi_force.addPerTorsionParameter("theta0")

    residues = list(topology.residues())
    atom_by_res = []
    for res in residues:
        d = {}
        for atom in res.atoms():
            d[atom.name] = atom.index
        atom_by_res.append(d)

    n = len(residues)
    for i in range(1, n):
        prev = atom_by_res[i - 1]
        cur = atom_by_res[i]
        if ("C" in prev) and all(x in cur for x in ("N", "CA", "C")):
            phi_force.addTorsion(prev["C"], cur["N"], cur["CA"], cur["C"], [k, PHI0])
    for i in range(0, n - 1):
        cur = atom_by_res[i]
        nxt = atom_by_res[i + 1]
        if all(x in cur for x in ("N", "CA", "C")) and ("N" in nxt):
            psi_force.addTorsion(cur["N"], cur["CA"], cur["C"], nxt["N"], [k, PSI0])

    system.addForce(phi_force)
    system.addForce(psi_force)


def _add_positional_restraints_on_CA(topology, system, placed_ca_xyz_A, k_kcal_per_mol_per_A2=2.0):
    force = mm.CustomExternalForce("0.5*k*((x-x0)^2 + (y-y0)^2 + (z-z0)^2)")
    force.addPerParticleParameter("k")
    force.addPerParticleParameter("x0")
    force.addPerParticleParameter("y0")
    force.addPerParticleParameter("z0")

    k = k_kcal_per_mol_per_A2 * unit.kilocalorie_per_mole / (unit.angstrom ** 2)
    k = k * (unit.angstrom ** 2) / (unit.nanometer ** 2)

    residues = list(topology.residues())
    res_atoms = []
    for res in residues:
        d = {}
        for a in res.atoms():
            d[a.name] = a.index
        res_atoms.append(d)

    for i, (xA, yA, zA) in enumerate(placed_ca_xyz_A):
        if i < len(res_atoms) and "CA" in res_atoms[i]:
            idx = int(res_atoms[i]["CA"])
            force.addParticle(idx, [k, xA * 0.1, yA * 0.1, zA * 0.1])

    system.addForce(force)


def _openmm_minimize_with_frame(
    in_pdb: str,
    out_pdb: str,
    placed_ca_xyz_A,
    max_steps=2000,
    ph=7.0,
    ca_k=2.0,
    add_alpha_restraints=True,
):
    tmp_pdb = in_pdb + ".oxt.pdb"
    _ensure_c_terminus_oxt(in_pdb, tmp_pdb, chain_id="P")

    with open(tmp_pdb, "r") as f:
        lines = f.read().splitlines()
    if not any(l.startswith("TER") for l in lines):
        lines.append("TER")
    if not any(l.startswith("END") for l in lines):
        lines.append("END")
    with open(tmp_pdb, "w") as f:
        f.write("\n".join(lines) + "\n")

    pdb = app.PDBFile(tmp_pdb)
    ff = app.ForceField("amber14/protein.ff14SB.xml", "amber14/tip3pfb.xml")

    modeller = app.Modeller(pdb.topology, pdb.positions)
    modeller.addHydrogens(ff, pH=ph)

    system = ff.createSystem(modeller.topology, nonbondedMethod=app.NoCutoff, constraints=app.HBonds)

    if add_alpha_restraints:
        _add_alpha_phi_psi_restraints(modeller.topology, system, k_kcal_per_mol=0.2)

    _add_positional_restraints_on_CA(modeller.topology, system, placed_ca_xyz_A, k_kcal_per_mol_per_A2=ca_k)

    integrator = mm.LangevinMiddleIntegrator(300 * unit.kelvin, 1.0 / unit.picosecond, 0.004 * unit.picoseconds)
    try:
        platform = Platform.getPlatformByName("CUDA")
    except Exception:
        platform = Platform.getPlatformByName("CPU")

    sim = app.Simulation(modeller.topology, system, integrator, platform)
    sim.context.setPositions(modeller.positions)
    sim.minimizeEnergy(maxIterations=int(max_steps))
    state = sim.context.getState(getPositions=True)
    pos = state.getPositions()

    with open(out_pdb, "w") as f:
        app.PDBFile.writeFile(modeller.topology, pos, f, keepIds=True)

    try:
        os.remove(tmp_pdb)
    except Exception:
        pass


def build_place_and_write_helix_fullatom(
    receptor_pdb: str,
    peptide_seq: str,
    out_pdb: str,
    phi_deg=-57.0,
    psi_deg=-47.0,
    tries=48,
    margin=2.5,
    seed=123,
    do_openmm_min=False,
    max_steps=2000,
    ca_k=2.0,
):
    if not PB_OK:
        raise RuntimeError("PeptideBuilder 未安装：pip install peptidebuilder")

    peptide_seq = sanitize_sequence(peptide_seq)
    struct = _build_fullatom_peptide_helix(peptide_seq, phi_deg=phi_deg, psi_deg=psi_deg)

    import numpy as np
    ca_atoms = [a for a in struct.get_atoms() if a.get_name() == "CA"]
    ca_xyz = torch.tensor(np.array([a.get_coord() for a in ca_atoms], dtype=np.float32))

    rec_ca, pocket_center = _pocket_center_from_receptor(receptor_pdb)
    placed_ca = _rigid_place_near_pocket(ca_xyz, rec_ca, pocket_center, tries=tries, margin=margin, seed=seed)
    placed_ca_np = placed_ca.cpu().numpy()

    src = ca_xyz.cpu().numpy()
    R, t = _kabsch_align(src, placed_ca_np)
    for atom in struct.get_atoms():
        x = atom.get_coord().astype("float64")
        atom.set_coord((R @ x) + t)

    if do_openmm_min and OPENMM_OK:
        raw_tmp = out_pdb + ".raw_tmp.pdb"
        _save_structure(struct, raw_tmp)
        _openmm_minimize_with_frame(raw_tmp, out_pdb, placed_ca_np, max_steps=max_steps, ca_k=ca_k, add_alpha_restraints=True)
        try:
            os.remove(raw_tmp)
        except Exception:
            pass
    else:
        _save_structure(struct, out_pdb)

    return {"final_pdb": out_pdb}


# =========================
# 8) Sampling pipeline
# =========================
@torch.no_grad()
def sample_one(
    G: MSADiffGenerator,
    D: MultiScaleDiscriminator,
    protein_pdb: str,
    support_pdbs: List[str],
    K: int,
    max_prot_len: int,
    max_pep_len: int,
    T: int,
    guidance_scale: float,
    seq_topk: int,
    temperature: float,
    helix_seq_bias: float,
    device,
    seed: int,
) -> Dict:
    set_seed(seed)

    prot_seq, prot_ca = parse_pdb_chain_sequence(protein_pdb)
    prot_seq = sanitize_sequence(prot_seq)
    prot_ids = torch.tensor(aa1_to_ids(prot_seq), dtype=torch.long)
    prot_tors = compute_coarse_torsion_like(prot_ca)

    prot_ids = pad_1d(prot_ids, max_prot_len, PAD_ID).unsqueeze(0).to(device)
    prot_tors = pad_2d(prot_tors, max_prot_len).unsqueeze(0).to(device)
    prot_mask = (prot_ids != PAD_ID).float()

    _, prot_pooled = G.encode_protein(prot_ids, prot_tors, prot_mask)

    sup_ids, sup_mask = load_support_tensor(support_pdbs, K=K, max_pep_len=max_pep_len, device=device)
    z_meta = G.build_meta_prototype(sup_ids, sup_mask)

    pep_mask = torch.ones((1, max_pep_len), device=device)
    sched = DiffusionSchedule(T=T, device=device)
    sec_summary = torch.zeros((1, G.d_model), device=device)

    pep_lat = ddpm_sample_global_latent(
        G=G,
        sched=sched,
        prot_pooled=prot_pooled,
        z_meta=z_meta,
        pep_mask=pep_mask,
        sec_summary=sec_summary,
        guidance_scale=guidance_scale,
    )

    seq, _ = latent_to_sequence_and_torsion(
        G=G,
        pep_lat=pep_lat,
        pep_mask=pep_mask,
        topk=seq_topk,
        temperature=temperature,
        helix_seq_bias=helix_seq_bias,
    )

    d_out = D(pep_lat, pep_mask, prot_pooled)
    return {
        "seq": seq,
        "bind_score": float(d_out["bind"].item()),
        "fold_score": float(d_out["fold"].item()),
        "motif_score": float(d_out["motif"].item()),
        "seed": seed,
    }


def find_receptor_pdbs(test_root: str, receptor_name: str = "receptor.pdb") -> List[Tuple[str, str]]:
    """
    返回 [(protein_id, receptor_pdb_path), ...]
    假设结构：test_root/<protein_id>/receptor.pdb
    """
    out = []
    if not os.path.isdir(test_root):
        raise ValueError(f"--test_root not a directory: {test_root}")
    for name in sorted(os.listdir(test_root)):
        d = os.path.join(test_root, name)
        if not os.path.isdir(d):
            continue
        p = os.path.join(d, receptor_name)
        if os.path.isfile(p):
            out.append((name, p))
    return out


def _validate_support_paths(paths: List[str]) -> List[str]:
    ok = []
    for p in paths:
        if os.path.isfile(p) and p.lower().endswith(".pdb"):
            ok.append(p)
    return ok


def main():
    ap = argparse.ArgumentParser()

    ap.add_argument("--ckpt", type=str, required=True, help="checkpoint from training (ckpt_stepXXX.pt)")
    ap.add_argument("--test_root", type=str, required=True, help="test set root, e.g. /root/.../PPDbench")

    ap.add_argument("--support_map", type=str, required=True,
                    help="support_map_test2trainTop2.json (per-test protein support pdb list)")

    ap.add_argument("--K", type=int, default=4)
    ap.add_argument("--num_peptides_per_protein", type=int, default=5,
                    help="how many peptides (final pdbs) to generate per protein")

    ap.add_argument("--outdir", type=str, default="./testset_out_rank_peptide")

    ap.add_argument("--max_prot_len", type=int, default=1024)
    ap.add_argument("--max_pep_len", type=int, default=32)
    ap.add_argument("--T", type=int, default=200)

    ap.add_argument("--d_model", type=int, default=256)
    ap.add_argument("--cpu", action="store_true")

    # sampling controls
    ap.add_argument("--guidance_scale", type=float, default=0.0)
    ap.add_argument("--seq_topk", type=int, default=10)
    ap.add_argument("--temperature", type=float, default=1.0)
    ap.add_argument("--helix_seq_bias", type=float, default=1.0, help="try 0.5~2.0")

    # helix/full-atom controls
    ap.add_argument("--helix_phi", type=float, default=-57.0)
    ap.add_argument("--helix_psi", type=float, default=-47.0)
    ap.add_argument("--place_tries", type=int, default=48)
    ap.add_argument("--place_margin", type=float, default=2.5)

    ap.add_argument("--openmm_min", action="store_true", help="use OpenMM minimization (optional)")
    ap.add_argument("--min_steps", type=int, default=2000)
    ap.add_argument("--ca_k", type=float, default=2.0, help="CA positional restraint strength")

    ap.add_argument("--seed", type=int, default=123)

    args = ap.parse_args()

    if tqdm is None:
        raise RuntimeError("需要进度条：请先 pip install tqdm")

    device = torch.device("cpu" if args.cpu or (not torch.cuda.is_available()) else "cuda")

    os.makedirs(args.outdir, exist_ok=True)

    if not PB_OK:
        raise RuntimeError("PeptideBuilder 未安装：pip install peptidebuilder")
    if args.openmm_min and not OPENMM_OK:
        print("[WARN] --openmm_min was set but OpenMM is not available; will write without minimization.")

    support_map = _read_support_map(args.support_map)

    # load models
    G = MSADiffGenerator(vocab_size=VOCAB_SIZE, d_model=args.d_model).to(device).eval()
    D = MultiScaleDiscriminator(d_model=args.d_model).to(device).eval()

    ckpt = torch.load(args.ckpt, map_location=device)
    if "G" in ckpt:
        G.load_state_dict(ckpt["G"], strict=True)
    else:
        G.load_state_dict(ckpt, strict=False)
    if "D" in ckpt:
        D.load_state_dict(ckpt["D"], strict=True)

    targets = find_receptor_pdbs(args.test_root, receptor_name="receptor.pdb")
    if len(targets) == 0:
        raise RuntimeError(f"No receptor.pdb found under: {args.test_root}")

    # 蛋白总进度条
    pbar_prot = tqdm(targets, desc="Proteins", total=len(targets), dynamic_ncols=True)

    global_seed = args.seed
    for prot_id, receptor_pdb in pbar_prot:
        prot_outdir = os.path.join(args.outdir, prot_id)
        os.makedirs(prot_outdir, exist_ok=True)

        # 从 support_map 取这个测试蛋白的 support pdb 列表
        support_pdbs = _get_support_pdbs_for_test_id(support_map, prot_id)
        support_pdbs = _validate_support_paths(support_pdbs)

        if len(support_pdbs) == 0:
            # 不直接崩：写个 warning 并跳过（你也可以改成 raise）
            print(f"[WARN] {prot_id}: support list is empty after validation. Skipped.")
            continue

        num_need = int(args.num_peptides_per_protein)

        # 内部进度条：采样
        pbar_samp = tqdm(range(num_need), desc=f"{prot_id} sampling", total=num_need, leave=False, dynamic_ncols=True)

        results = []
        for _ in pbar_samp:
            res = sample_one(
                G=G,
                D=D,
                protein_pdb=receptor_pdb,
                support_pdbs=support_pdbs,
                K=args.K,
                max_prot_len=args.max_prot_len,
                max_pep_len=args.max_pep_len,
                T=args.T,
                guidance_scale=args.guidance_scale,
                seq_topk=args.seq_topk,
                temperature=args.temperature,
                helix_seq_bias=args.helix_seq_bias,
                device=device,
                seed=global_seed,
            )
            global_seed += 1
            results.append(res)

        # rank by bind_score
        results.sort(key=lambda x: x["bind_score"], reverse=True)
        top = results[:num_need]

        # 内部进度条：写 PDB
        pbar_write = tqdm(range(len(top)), desc=f"{prot_id} writing", total=len(top), leave=False, dynamic_ncols=True)

        summary = []
        for idx in pbar_write:
            rank = idx + 1
            r = top[idx]
            seq = r["seq"]

            out_pdb = os.path.join(prot_outdir, f"rank{rank:02d}_peptide.pdb")

            build_place_and_write_helix_fullatom(
                receptor_pdb=receptor_pdb,
                peptide_seq=seq,
                out_pdb=out_pdb,
                phi_deg=args.helix_phi,
                psi_deg=args.helix_psi,
                tries=args.place_tries,
                margin=args.place_margin,
                seed=r["seed"],
                do_openmm_min=bool(args.openmm_min and OPENMM_OK),
                max_steps=args.min_steps,
                ca_k=args.ca_k,
            )

            summary.append({
                "protein_id": prot_id,
                "receptor_pdb": receptor_pdb,
                "rank": rank,
                "seq": seq,
                "bind_score": r["bind_score"],
                "fold_score": r["fold_score"],
                "motif_score": r["motif_score"],
                "peptide_pdb": out_pdb,
                "openmm_min": bool(args.openmm_min and OPENMM_OK),
                "seed": r["seed"],
                "support_count": len(support_pdbs),
            })

        with open(os.path.join(prot_outdir, "summary.json"), "w", encoding="utf-8") as f:
            json.dump(summary, f, ensure_ascii=False, indent=2)

        with open(os.path.join(prot_outdir, "topN.fasta"), "w", encoding="utf-8") as f:
            for s in summary:
                f.write(f">rank{s['rank']:02d} bind={s['bind_score']:.3f} seed={s['seed']} supportN={s['support_count']}\n{s['seq']}\n")

    print(f"[OK] finished. Output root: {args.outdir}")


if __name__ == "__main__":
    main()




'''

python /root/autodl-tmp/TargetRFdiffusion/utils/sample/sample_PPDbench.py \
  --ckpt /root/autodl-tmp/TargetRFdiffusion/train_model_out/ckpt_step32500.pt \
  --test_root /root/autodl-tmp/TargetRFdiffusion/PPDbench \
  --support_map /root/autodl-tmp/TargetRFdiffusion/utils/sample/support_map_test2trainTop2.json \
  --K 4 \
  --num_peptides_per_protein 5 \
  --max_pep_len 20 \
  --helix_seq_bias 1.0 \
  --openmm_min \
  --outdir /root/autodl-tmp/TargetRFdiffusion/PPBench_out_peptide

  
python /root/autodl-tmp/TargetRFdiffusion/utils/sample/sample_PPDbench.py \
  --ckpt /root/autodl-tmp/TargetRFdiffusion/train_model_out/ckpt_step80500.pt \
  --test_root /root/autodl-tmp/TargetRFdiffusion/data/case/data \
  --support_map /root/autodl-tmp/TargetRFdiffusion/utils/sample/support_map_case2trainTop2.json \
  --K 4 \
  --num_peptides_per_protein 8 \
  --max_pep_len 20 \
  --helix_seq_bias 1.0 \
  --openmm_min \
  --outdir /root/autodl-tmp/TargetRFdiffusion/data/case/TargetPep-Diff2


'''