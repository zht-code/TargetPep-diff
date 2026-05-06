#!/usr/bin/env python3
# -*- coding: utf-8 -*-

import os, re, json, shutil, argparse, subprocess, glob
from typing import Optional, Tuple, Dict, List
import numpy as np
from tqdm import tqdm
from Bio import PDB
from concurrent.futures import ThreadPoolExecutor, as_completed

# ======= 默认路径（按你的新数据组织方式）=======
DEFAULT_RECEPTOR_ROOT = "/root/autodl-tmp/TargetRFdiffusion/PPDbench"
DEFAULT_PEPTIDE_ROOT  = "/root/autodl-tmp/TargetRFdiffusion/PPBench_out_peptide"
DEFAULT_OUT_JSON      = "/root/autodl-tmp/TargetRFdiffusion/data/PPDbench_hdock_scores_testset.json"
DEFAULT_WORK_ROOT     = "/root/autodl-tmp/hdock_testset"

DEFAULT_HDOCK_BIN    = "/root/autodl-fs/HDOCKlite/hdock"
DEFAULT_CREATEPL_BIN = "/root/autodl-fs/HDOCKlite/createpl"

SCORE_RE_LIST = [
    re.compile(r'(?i)\bscore\b\s*:?\s*([+-]?\d+(?:\.\d+)?)'),
    re.compile(r'(?i)\btotal\s*score\b\s*:?\s*([+-]?\d+(?:\.\d+)?)')
]

def _parse_best_score_in_textfile(path: str):
    if not path or not os.path.exists(path):
        return None
    best = None
    with open(path, "r", errors="ignore") as fh:
        for line in fh:
            for rgx in SCORE_RE_LIST:
                m = rgx.search(line)
                if m:
                    v = float(m.group(1))
                    best = v if best is None else (v if v < best else best)
    return best

def _find_any_out_file(workdir: str):
    candidates = [
        os.path.join(workdir, "hdock.out"),
        os.path.join(workdir, "Hdock.out"),
        os.path.join(workdir, "HDOCK.out"),
    ]
    for p in candidates:
        if os.path.exists(p):
            return p
    outs = glob.glob(os.path.join(workdir, "*.out"))
    if outs:
        return max(outs, key=lambda x: os.path.getsize(x))
    return None

def _parse_score_from_pdb(pdb_path: str):
    if not pdb_path or not os.path.exists(pdb_path):
        return None
    best = None
    with open(pdb_path, "r", errors="ignore") as fh:
        for line in fh:
            if line.startswith("REMARK"):
                for rgx in SCORE_RE_LIST:
                    m = rgx.search(line)
                    if m:
                        v = float(m.group(1))
                        best = v if best is None else (v if v < best else best)
    return best

# ======= 基础工具 =======
def is_heavy_atom(atom) -> bool:
    elem = getattr(atom, "element", "").strip().upper()
    name = atom.get_name().strip().upper()
    if elem:
        return elem != "H"
    return not name.startswith("H")

def geom_center(coords: np.ndarray) -> Tuple[float,float,float]:
    c = coords.mean(axis=0)
    return float(c[0]), float(c[1]), float(c[2])

def coords_of_chain(chain) -> np.ndarray:
    pts = []
    for res in chain:
        for atom in res:
            if is_heavy_atom(atom):
                pts.append(atom.coord)
    if not pts:
        return np.zeros((0,3), dtype=np.float64)
    return np.asarray(pts, dtype=np.float64)

def center_of_smallest_chain(pdb_path: str) -> Optional[Tuple[float,float,float]]:
    parser = PDB.PDBParser(QUIET=True)
    try:
        structure = parser.get_structure("complex", pdb_path)
    except Exception:
        return None
    model = next(structure.get_models())
    chains = list(model.get_chains())
    if not chains:
        return None

    def key_fn(ch):
        residues = [r for r in ch.get_residues()]
        heavy = sum(1 for r in ch for a in r if is_heavy_atom(a))
        return (len(residues), heavy)

    chains_sorted = sorted(chains, key=key_fn)
    for ch in chains_sorted:
        pts = coords_of_chain(ch)
        if pts.shape[0] > 0:
            return geom_center(pts)
    return None

def center_of_peptide_input(peptide_pdb: str) -> Optional[Tuple[float,float,float]]:
    parser = PDB.PDBParser(QUIET=True)
    try:
        structure = parser.get_structure("peptide", peptide_pdb)
    except Exception:
        return None
    pts = []
    for atom in structure.get_atoms():
        if is_heavy_atom(atom):
            pts.append(atom.coord)
    if not pts:
        return None
    return geom_center(np.asarray(pts, dtype=np.float64))

# ======= 运行 HDOCK + createpl =======
def run_hdock(workdir: str, receptor_pdb: str, peptide_pdb: str,
              hdock_bin: str, createpl_bin: str, timeout_s: int = 900,
              env_vars: Optional[dict] = None) -> Tuple[Optional[float], Optional[str], str]:
    os.makedirs(workdir, exist_ok=True)
    r_fn = os.path.join(workdir, "receptor.pdb")
    l_fn = os.path.join(workdir, "peptide.pdb")
    shutil.copy2(receptor_pdb, r_fn)
    shutil.copy2(peptide_pdb, l_fn)

    logs = []
    run_env = os.environ.copy()
    if env_vars:
        run_env.update(env_vars)

    cmd = [hdock_bin, "receptor.pdb", "peptide.pdb"]
    logs.append(f"[INFO] run: {' '.join(cmd)} (cwd={workdir})")
    try:
        proc = subprocess.run(cmd, cwd=workdir, stdout=subprocess.PIPE, stderr=subprocess.PIPE,
                              timeout=timeout_s, text=True, env=run_env)
        logs.append(proc.stdout or "")
        if proc.returncode != 0:
            logs.append(f"[WARN] hdock exit code {proc.returncode}: {proc.stderr}")
    except subprocess.TimeoutExpired:
        logs.append("[WARN] hdock timeout")
    except Exception as e:
        logs.append(f"[WARN] hdock failed: {e}")

    best_score = None
    hdock_out = _find_any_out_file(workdir)
    if hdock_out:
        val = _parse_best_score_in_textfile(hdock_out)
        if val is not None:
            best_score = val
    else:
        logs.append("[WARN] no *.out file found after hdock")

    docked_model = None
    best_model_pdb = None
    best_model_score = None

    if hdock_out and os.path.exists(hdock_out):
        cmd2 = [createpl_bin, os.path.basename(hdock_out), "top10.pdb", "-nmax", "10", "-complex", "-models"]
        logs.append(f"[INFO] run: {' '.join(cmd2)} (cwd={workdir})")
        try:
            proc2 = subprocess.run(cmd2, cwd=workdir, stdout=subprocess.PIPE, stderr=subprocess.PIPE,
                                   timeout=timeout_s, text=True, env=run_env)
            logs.append(proc2.stdout or "")
            if proc2.returncode != 0:
                logs.append(f"[WARN] createpl exit code {proc2.returncode}: {proc2.stderr}")
        except subprocess.TimeoutExpired:
            logs.append("[WARN] createpl timeout")
        except Exception as e:
            logs.append(f"[WARN] createpl failed: {e}")

        pdb_candidates: List[str] = []
        for pat in ("model_1.pdb", "top1.pdb", "complex_1.pdb"):
            p = os.path.join(workdir, pat)
            if os.path.exists(p):
                pdb_candidates.append(p)
        if not pdb_candidates:
            for p in glob.glob(os.path.join(workdir, "*.pdb")):
                base = os.path.basename(p).lower()
                if base not in ("receptor.pdb", "peptide.pdb"):
                    pdb_candidates.append(p)

        for p in pdb_candidates:
            val = _parse_score_from_pdb(p)
            if val is not None:
                if (best_model_score is None) or (val < best_model_score):
                    best_model_score = val
                    best_model_pdb = p

        if best_model_score is not None:
            if (best_score is None) or (best_model_score < best_score):
                best_score = best_model_score
            docked_model = best_model_pdb

        if docked_model is None and pdb_candidates:
            prefer = os.path.join(workdir, "model_1.pdb")
            docked_model = prefer if os.path.exists(prefer) else max(pdb_candidates, key=lambda x: os.path.getsize(x))

    return (best_score, docked_model, "\n".join(logs))

# ======= 任务封装（按 peptide 文件为粒度）=======
def task_one_pair(
    protein_id: str,
    receptor_pdb: str,
    peptide_pdb: str,
    work_root: str,
    hdock_bin: str,
    createpl_bin: str,
    timeout_s: int,
    env_vars: Optional[dict],
):
    pep_base = os.path.splitext(os.path.basename(peptide_pdb))[0]
    workdir = os.path.join(work_root, protein_id, pep_base)

    fallback_center = center_of_peptide_input(peptide_pdb) or (0.0, 0.0, 0.0)
    score, docked_model, logs = run_hdock(
        workdir, receptor_pdb, peptide_pdb,
        hdock_bin, createpl_bin,
        timeout_s=timeout_s, env_vars=env_vars
    )

    if docked_model and os.path.exists(docked_model):
        center = center_of_smallest_chain(docked_model) or fallback_center
    else:
        center = fallback_center

    entry = {
        "protein_id": protein_id,
        "receptor_pdb": receptor_pdb,
        "peptide_pdb": peptide_pdb,
        "center": {"center_x": float(center[0]), "center_y": float(center[1]), "center_z": float(center[2])},
    }
    if score is not None:
        entry["score"] = float(score)

    try:
        os.makedirs(workdir, exist_ok=True)
        with open(os.path.join(workdir, "run.log"), "w") as lf:
            lf.write(logs)
    except Exception:
        pass

    return (protein_id, peptide_pdb, entry)

# ======= 枚举测试集 protein -> receptor + peptides =======
def list_test_pairs(receptor_root: str, peptide_root: str, receptor_name="receptor.pdb",
                    peptide_glob="rank*_peptide.pdb") -> List[Tuple[str, str, List[str]]]:
    """
    返回 [(protein_id, receptor_pdb, [peptide_pdb...]), ...]
    受体: receptor_root/<protein_id>/receptor.pdb
    多肽: peptide_root/<protein_id>/rank*_peptide.pdb
    """
    out = []
    if not os.path.isdir(receptor_root):
        raise ValueError(f"--receptor_root not a directory: {receptor_root}")
    if not os.path.isdir(peptide_root):
        raise ValueError(f"--peptide_root not a directory: {peptide_root}")

    ids = sorted([d for d in os.listdir(receptor_root) if os.path.isdir(os.path.join(receptor_root, d))])
    for pid in ids:
        receptor_pdb = os.path.join(receptor_root, pid, receptor_name)
        if not os.path.exists(receptor_pdb):
            continue
        pep_dir = os.path.join(peptide_root, pid)
        pep_list = sorted(glob.glob(os.path.join(pep_dir, peptide_glob))) if os.path.isdir(pep_dir) else []
        pep_list = [os.path.abspath(p) for p in pep_list]
        if pep_list:
            out.append((pid, os.path.abspath(receptor_pdb), pep_list))
    return out

# ======= 主流程 =======
def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--receptor_root", default=DEFAULT_RECEPTOR_ROOT, help="PPDbench root: <id>/receptor.pdb")
    ap.add_argument("--peptide_root",  default=DEFAULT_PEPTIDE_ROOT,  help="PPBench_out_peptide root: <id>/rank*.pdb")
    ap.add_argument("--peptide_glob",  default="rank*_peptide.pdb", help="glob under peptide_root/<id>/")
    ap.add_argument("--out_json",      default=DEFAULT_OUT_JSON, help="overall json output")
    ap.add_argument("--work_root",     default=DEFAULT_WORK_ROOT, help="HDOCK work root")
    ap.add_argument("--hdock_bin",     default=DEFAULT_HDOCK_BIN, help="hdock executable")
    ap.add_argument("--createpl_bin",  default=DEFAULT_CREATEPL_BIN, help="createpl executable")
    ap.add_argument("--timeout", type=int, default=900, help="timeout per pair (sec)")
    ap.add_argument("--skip_existing", action="store_true", help="skip if already in json")
    ap.add_argument("--num_workers", type=int, default=40, help="thread workers")
    ap.add_argument("--gpus", type=str, default="0", help="comma-separated GPU list for CUDA_VISIBLE_DEVICES tagging")
    args = ap.parse_args()

    os.makedirs(os.path.dirname(args.out_json), exist_ok=True)
    os.makedirs(args.work_root, exist_ok=True)

    # 读取总体结果（结构：overall[protein_id][peptide_pdb] = entry）
    overall: Dict[str, Dict[str, Dict]] = {}
    if os.path.exists(args.out_json):
        try:
            with open(args.out_json, "r") as fh:
                overall = json.load(fh)
        except Exception:
            overall = {}

    # GPU 列表（如果 hdock 不用GPU，这只是限制/标识）
    gpu_list: List[Optional[int]] = []
    if args.gpus.strip():
        try:
            gpu_list = [int(x.strip()) for x in args.gpus.split(",") if x.strip() != ""]
        except Exception:
            gpu_list = []
    if not gpu_list:
        gpu_list = [None] * max(1, args.num_workers)

    pairs = list_test_pairs(
        receptor_root=args.receptor_root,
        peptide_root=args.peptide_root,
        receptor_name="receptor.pdb",
        peptide_glob=args.peptide_glob
    )
    if not pairs:
        raise RuntimeError("No valid (receptor, peptides) pairs found. Check roots and file names.")

    # 准备任务
    tasks = []
    assign_idx = 0
    for pid, receptor_pdb, pep_list in pairs:
        for pep in pep_list:
            if args.skip_existing and pid in overall and pep in overall[pid]:
                continue
            gpu_id = gpu_list[assign_idx % len(gpu_list)]
            assign_idx += 1
            env_vars = {"CUDA_VISIBLE_DEVICES": str(gpu_id)} if gpu_id is not None else None
            tasks.append((pid, receptor_pdb, pep, env_vars))

    print(f"[INFO] proteins={len(pairs)}, total_pairs={sum(len(x[2]) for x in pairs)}, to_run={len(tasks)}")

    num_workers = max(1, args.num_workers)

    with ThreadPoolExecutor(max_workers=num_workers) as ex:
        futures = []
        for pid, receptor_pdb, pep, env_vars in tasks:
            futures.append(ex.submit(
                task_one_pair,
                pid, receptor_pdb, pep,
                args.work_root,
                args.hdock_bin, args.createpl_bin,
                args.timeout, env_vars
            ))

        for fut in tqdm(as_completed(futures), total=len(futures), desc=f"HDOCK (threads x{num_workers})"):
            pid, pep, entry = fut.result()
            overall.setdefault(pid, {})
            overall[pid][pep] = entry

            # 每 20 个落盘一次（防崩）
            if sum(len(v) for v in overall.values()) % 20 == 0:
                try:
                    with open(args.out_json, "w") as fh:
                        json.dump(overall, fh, indent=2)
                except Exception:
                    pass

            # 同时写每蛋白一个 json 到 peptide_root/<pid>/hdock_scores.json
            try:
                per_json = os.path.join(args.peptide_root, pid, "hdock_scores.json")
                os.makedirs(os.path.dirname(per_json), exist_ok=True)
                with open(per_json, "w") as fh:
                    json.dump(overall[pid], fh, indent=2)
            except Exception:
                pass

    with open(args.out_json, "w") as fh:
        json.dump(overall, fh, indent=2)

    print(f"\n[OK] Saved overall JSON to {args.out_json}")
    print(f"[OK] Per-protein JSON saved to {args.peptide_root}/<protein_id>/hdock_scores.json")
    print(f"[OK] Workdir root: {args.work_root}")

if __name__ == "__main__":
    main()



'''

python /root/autodl-tmp/TargetRFdiffusion/utils/evaluate/PPDbench_vina_multi_gpu.py \
  --receptor_root /root/autodl-tmp/TargetRFdiffusion/PPDbench \
  --peptide_root  /root/autodl-tmp/TargetRFdiffusion/PPBench_out_peptide \
  --peptide_glob "rank*_peptide.pdb" \
  --out_json /root/autodl-tmp/TargetRFdiffusion/data/PPDbench_hdock_scores.json \
  --work_root /root/autodl-tmp/hdock_testset \
  --num_workers 60 \
  --gpus "0" \
  --skip_existing
python /root/autodl-tmp/TargetRFdiffusion/utils/evaluate/PPDbench_vina_multi_gpu.py \
  --receptor_root /root/autodl-tmp/TargetRFdiffusion/PPDbench \
  --peptide_root  /root/autodl-tmp/TargetRFdiffusion/PPBench_out_peptide_global_only \
  --peptide_glob "rank*_peptide.pdb" \
  --out_json /root/autodl-tmp/TargetRFdiffusion/data/PPDbench_hdock_scores_global_only.json \
  --work_root /root/autodl-tmp/hdock_testset_global_only \
  --num_workers 60 \
  --gpus "0" \
  --skip_existing
python /root/autodl-tmp/TargetRFdiffusion/utils/evaluate/PPDbench_vina_multi_gpu.py \
  --receptor_root /root/autodl-tmp/TargetRFdiffusion/PPDbench \
  --peptide_root  /root/autodl-tmp/TargetRFdiffusion/PPBench_out_peptide_nometa \
  --peptide_glob "rank*_peptide.pdb" \
  --out_json /root/autodl-tmp/TargetRFdiffusion/data/PPDbench_hdock_scores_nometa.json \
  --work_root /root/autodl-tmp/hdock_testset_nometa \
  --num_workers 60 \
  --gpus "1" \
  --skip_existing
python /root/autodl-tmp/TargetRFdiffusion/utils/evaluate/PPDbench_vina_multi_gpu.py \
  --receptor_root /root/autodl-tmp/TargetRFdiffusion/PPDbench \
  --peptide_root  /root/autodl-tmp/TargetRFdiffusion/PPBench_out_peptide_pure_diffusion \
  --peptide_glob "rank*_peptide.pdb" \
  --out_json /root/autodl-tmp/TargetRFdiffusion/data/PPDbench_hdock_scores_pure_diffusion.json \
  --work_root /root/autodl-tmp/hdock_testset_pure_diffusion \
  --num_workers 60 \
  --gpus "2" \
  --skip_existing

case
python /root/autodl-tmp/TargetRFdiffusion/utils/evaluate/PPDbench_vina_multi_gpu.py \
  --receptor_root /root/autodl-tmp/TargetRFdiffusion/data/case/data \
  --peptide_root  /root/autodl-tmp/TargetRFdiffusion/data/case/TargetPep-Diff2 \
  --peptide_glob "rank*_peptide.pdb" \
  --out_json /root/autodl-tmp/TargetRFdiffusion/data/case/case_hdock_scores.json \
  --work_root /root/autodl-tmp/hdock_caseset \
  --num_workers 60 \
  --gpus "0" \
  --skip_existing

'''