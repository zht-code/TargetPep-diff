import os
import glob
import json
import argparse
import subprocess
from typing import Dict, List, Tuple, Optional

from Bio.PDB import PDBParser
from Bio.Data.IUPACData import protein_letters_3to1

AA3_TO_1 = {k.upper(): v for k, v in protein_letters_3to1.items()}

def parse_receptor_seq_first_chain(pdb_path: str) -> str:
    """
    从 receptor.pdb 取第一条链的序列（只取标准氨基酸，按残基顺序）。
    """
    parser = PDBParser(QUIET=True)
    s = parser.get_structure("x", pdb_path)
    model = next(s.get_models())
    chain = next(model.get_chains())

    seq = []
    for res in chain:
        if res.id[0] != " ":
            continue
        resname = str(res.resname).upper()
        if resname in AA3_TO_1:
            seq.append(AA3_TO_1[resname])
    return "".join(seq)

def find_targets(root: str, receptor_name="receptor.pdb") -> List[Tuple[str, str]]:
    """
    root/<target_id>/<receptor.pdb>
    返回 [(target_id, receptor_pdb_path), ...]
    """
    out = []
    for d in sorted(glob.glob(os.path.join(root, "*"))):
        if not os.path.isdir(d):
            continue
        tid = os.path.basename(d)
        rp = os.path.join(d, receptor_name)
        if os.path.isfile(rp):
            out.append((tid, rp))
    return out

def write_fasta(pairs: List[Tuple[str, str]], out_fa: str):
    """
    pairs: [(id, seq), ...]
    """
    os.makedirs(os.path.dirname(out_fa), exist_ok=True)
    with open(out_fa, "w") as f:
        for pid, seq in pairs:
            if not seq:
                continue
            f.write(f">{pid}\n{seq}\n")

def run(cmd: List[str]):
    print("[RUN]", " ".join(cmd), flush=True)
    p = subprocess.run(cmd, stdout=subprocess.PIPE, stderr=subprocess.PIPE, text=True)
    if p.returncode != 0:
        print("\n[MMSEQS STDOUT]\n", p.stdout)
        print("\n[MMSEQS STDERR]\n", p.stderr)
        raise subprocess.CalledProcessError(p.returncode, cmd)
    return p


def mmseqs_createdb(mmseqs_bin: str, fasta: str, db: str):
    run([mmseqs_bin, "createdb", fasta, db])

def mmseqs_createindex(mmseqs_bin: str, db: str, tmp: str):
    # gpu 版也支持 createindex
    os.makedirs(tmp, exist_ok=True)
    run([mmseqs_bin, "createindex", db, tmp])

def mmseqs_search(mmseqs_bin: str, qdb: str, tdb: str, resdb: str, tmp: str, threads: int = 8):
    os.makedirs(tmp, exist_ok=True)
    run([mmseqs_bin, "search", qdb, tdb, resdb, tmp, "--threads", str(threads)])

def mmseqs_convertalis(mmseqs_bin: str, qdb: str, tdb: str, resdb: str, out_tsv: str):
    os.makedirs(os.path.dirname(out_tsv), exist_ok=True)
    # 输出：query target fident alnlen mism gapopen qstart qend tstart tend evalue bits
    run([mmseqs_bin, "convertalis", qdb, tdb, resdb, out_tsv, "--format-output",
         "query,target,fident,alnlen,evalue,bits"])

def parse_mmseqs_tsv(tsv_path: str) -> Dict[str, List[Tuple[str, float, float]]]:
    """
    返回：hits[query] = [(target, bits, fident), ...] 按 bits 降序
    """
    hits: Dict[str, List[Tuple[str, float, float]]] = {}
    with open(tsv_path, "r") as f:
        for line in f:
            line = line.strip()
            if not line:
                continue
            q, t, fident, alnlen, evalue, bits = line.split("\t")
            bits = float(bits)
            fident = float(fident)
            hits.setdefault(q, []).append((t, bits, fident))
    for q in hits:
        hits[q].sort(key=lambda x: x[1], reverse=True)
    return hits

def collect_cands(train_root: str, train_id: str, cands_subdir: str, exts=(".pdb",)) -> List[str]:
    """
    收集 train_root/train_id/<cands_subdir> 下的 pdb
    """
    d = os.path.join(train_root, train_id, cands_subdir)
    if not os.path.isdir(d):
        return []
    files = []
    for ext in exts:
        files.extend(glob.glob(os.path.join(d, f"*{ext}")))
    files.sort()
    return files

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--mmseqs", type=str, required=True,
                    help="mmseqs binary path, e.g. /root/autodl-tmp/mmseqs-linux-gpu/mmseqs/bin/mmseqs")
    ap.add_argument("--train_root", type=str, required=True,
                    help="train set root, contains <id>/receptor.pdb and <id>/cands/*.pdb")
    ap.add_argument("--test_root", type=str, required=True,
                    help="test set root, contains <id>/receptor.pdb")
    ap.add_argument("--out_json", type=str, required=True,
                    help="output json mapping test_id -> support pdb list")
    ap.add_argument("--cands_subdir", type=str, default="cands",
                    help="subdir name under each train protein dir that stores peptides (default: cands)")
    ap.add_argument("--top_train", type=int, default=2,
                    help="for each test protein, take top N nearest train proteins (default: 2)")
    ap.add_argument("--threads", type=int, default=8)
    ap.add_argument("--workdir", type=str, default="./mmseqs_work_support",
                    help="where to store mmseqs db/tmp files")
    ap.add_argument("--receptor_name", type=str, default="receptor.pdb")
    args = ap.parse_args()

    mmseqs_bin = args.mmseqs
    workdir = os.path.abspath(args.workdir)
    os.makedirs(workdir, exist_ok=True)

    # 1) gather train/test receptors
    train_targets = find_targets(args.train_root, receptor_name=args.receptor_name)
    test_targets  = find_targets(args.test_root,  receptor_name=args.receptor_name)
    print(f"[INFO] train proteins: {len(train_targets)}")
    print(f"[INFO] test  proteins: {len(test_targets)}")

    # 2) write train/test fasta
    train_fa = os.path.join(workdir, "train.fasta")
    test_fa  = os.path.join(workdir, "test.fasta")

    train_pairs = []
    for tid, rp in train_targets:
        seq = parse_receptor_seq_first_chain(rp)
        if seq:
            train_pairs.append((tid, seq))
    test_pairs = []
    for tid, rp in test_targets:
        seq = parse_receptor_seq_first_chain(rp)
        if seq:
            test_pairs.append((tid, seq))

    write_fasta(train_pairs, train_fa)
    write_fasta(test_pairs, test_fa)

    # 3) mmseqs db build
    train_db = os.path.join(workdir, "train_db")
    test_db  = os.path.join(workdir, "test_db")
    tmpdir   = os.path.join(workdir, "tmp")
    res_db   = os.path.join(workdir, "res_db")
    out_tsv  = os.path.join(workdir, "hits.tsv")

    mmseqs_createdb(mmseqs_bin, train_fa, train_db)
    mmseqs_createindex(mmseqs_bin, train_db, tmpdir)

    mmseqs_createdb(mmseqs_bin, test_fa, test_db)

    # 4) search test -> train
    mmseqs_search(mmseqs_bin, test_db, train_db, res_db, tmpdir, threads=args.threads)
    mmseqs_convertalis(mmseqs_bin, test_db, train_db, res_db, out_tsv)

    hits = parse_mmseqs_tsv(out_tsv)

    # 5) build mapping: for each test protein, pick top_train nearest train proteins
    mapping = {}
    missing = []
    for test_id, _ in test_targets:
        if test_id not in hits or len(hits[test_id]) == 0:
            missing.append(test_id)
            mapping[test_id] = {"nearest_train": [], "support_pdbs": []}
            continue

        top = hits[test_id][:args.top_train]
        nearest = [t for (t, bits, fident) in top]

        support_pdbs = []
        for train_id in nearest:
            cands = collect_cands(args.train_root, train_id, args.cands_subdir, exts=(".pdb",))
            support_pdbs.extend(cands)

        mapping[test_id] = {
            "nearest_train": nearest,
            "support_pdbs": support_pdbs,
        }

    os.makedirs(os.path.dirname(os.path.abspath(args.out_json)), exist_ok=True)
    with open(args.out_json, "w", encoding="utf-8") as f:
        json.dump(mapping, f, ensure_ascii=False, indent=2)

    print(f"[OK] wrote mapping to: {args.out_json}")
    if missing:
        print(f"[WARN] {len(missing)} test proteins had no hits (first 10): {missing[:10]}")

if __name__ == "__main__":
    main()


'''

python /root/autodl-tmp/TargetRFdiffusion/utils/sample/build_support_by_mmseqs.py \
  --mmseqs /root/autodl-tmp/mmseqs-linux-gpu/mmseqs/bin/mmseqs \
  --train_root /root/autodl-tmp/TargetRFdiffusion/train_data \
  --test_root /root/autodl-tmp/TargetRFdiffusion/PPDbench \
  --cands_subdir cands \
  --top_train 2 \
  --threads 20 \
  --workdir /root/autodl-tmp/mmseqs_work_support \
  --out_json /root/autodl-tmp/TargetRFdiffusion/utils/sample/support_map_test2trainTop2.json

  
构建case的support:
python /root/autodl-tmp/TargetRFdiffusion/utils/sample/build_support_by_mmseqs.py \
  --mmseqs /root/autodl-tmp/mmseqs-linux-gpu/mmseqs/bin/mmseqs \
  --train_root /root/autodl-tmp/TargetRFdiffusion/train_data \
  --test_root /root/autodl-tmp/TargetRFdiffusion/data/case/data \
  --cands_subdir cands \
  --top_train 2 \
  --threads 20 \
  --workdir /root/autodl-tmp/mmseqs_work_support \
  --out_json /root/autodl-tmp/TargetRFdiffusion/utils/sample/support_map_case2trainTop2.json

rm -f /root/autodl-tmp/mmseqs_work_support/res_db*
rm -rf /root/autodl-tmp/mmseqs_work_support/tmp
rm -f /root/autodl-tmp/mmseqs_work_support/hits.tsv


'''