# TargetRFdiffusion

本仓库包含 **TargetPep-Diff 多肽生成模型**的训练脚本与基于测试集的推理采样脚本。以下内容仅说明**环境安装**、**训练**与**推理**。

---

## 环境安装

推荐使用 Python 3.10+，并单独创建虚拟环境。

```bash
python -m venv .venv
# Windows:
.venv\Scripts\activate
# Linux / macOS:
# source .venv/bin/activate

pip install -r requirements.txt
```

依赖说明见项目根目录下的 `requirements.txt`。若你在推理阶段需要 `--openmm_min`（OpenMM 最小化），请自行安装 `openmm`（并取消 `requirements.txt` 中对应行的注释或使用 `pip install openmm`）。

**PyTorch / CUDA**：若需 GPU，请根据本机 CUDA 版本从 [PyTorch 官网](https://pytorch.org/get-started/locally/) 选择对应的 `torch` 安装命令；可先用 `requirements.txt` 安装其余包，再单独安装匹配的 `torch`。

---

## 训练

入口脚本：`train_msadiff.py`。

训练数据索引为 CSV，需至少包含三列：`target_id`、`protein_pdb`、`peptide_pdb`（与仓库内 `pairs.csv` 格式一致）。请将 CSV 中 PDB 路径**改为你本机实际路径**，或与数据目录对齐后放置 `pairs.csv`。

示例（请把路径换成你的项目目录）：

```bash
python train_msadiff.py ^
  --csv pairs.csv ^
  --out train_model_out ^
  --cache ./tmp_cache ^
  --epochs 30 ^
  --batch_size 8
```

Linux / macOS 将 `^` 换为行末 `\`。

常用参数说明：

| 参数 | 含义 |
|------|------|
| `--csv` | 训练对表（`pairs.csv`） |
| `--out` | 日志、配置与 checkpoint 输出目录 |
| `--cache` | PDB 解析缓存目录 |
| `--epochs` | 训练轮数 |
| `--batch_size` | 批大小 |
| `--max_prot_len` / `--max_pep_len` | 蛋白 / 肽最大长度（padding 截断） |
| `--T` | 扩散步数 |
| `--K` | 每个 target 的 few-shot 支持肽数量 |
| `--ckpt_every` | 每隔多少 step 保存 `ckpt_step*.pt` |
| `--cpu` | 强制使用 CPU |

训练结束后，在 `--out` 目录下可找到 `ckpt_step{步数}.pt`、`train_log.jsonl`、`config.json`。

---

## 推理（采样）

入口脚本：`utils/sample/sample_PPDbench.py`。  
对测试集中每个含 `receptor.pdb` 的蛋白目录采样多肽，并依赖 **checkpoint**、**测试集根目录** 与 **support 映射 JSON**。

### 前置条件

- 已安装 `requirements.txt`（推理**必须**包含 `tqdm`、`peptidebuilder`）。
- 准备一个训练得到的 checkpoint，例如 `train_model_out/ckpt_step32500.pt`。
- `--test_root`：测试集根目录，其下每个样本子目录中应有 `receptor.pdb`。
- `--support_map`：JSON，为每个测试蛋白 ID 指定若干训练集中肽段 PDB 路径，用于 few-shot 条件（示例见 `utils/sample/support_map_test2trainTop2.json` 等）。可用 `utils/sample/build_support_by_mmseqs.py` 构建映射（按需）。

### 示例命令

**PPDbench 测试集示例**（路径请按本机修改）：

```bash
python utils/sample/sample_PPDbench.py ^
  --ckpt train_model_out/ckpt_step32500.pt ^
  --test_root PPDbench ^
  --support_map utils/sample/support_map_test2trainTop2.json ^
  --K 4 ^
  --num_peptides_per_protein 5 ^
  --max_pep_len 20 ^
  --helix_seq_bias 1.0 ^
  --openmm_min ^
  --outdir sample_out
```

若不使用 OpenMM 最小化，去掉 `--openmm_min`。

常用推理参数：

| 参数 | 含义 |
|------|------|
| `--ckpt` | 训练导出的 `ckpt_step*.pt` |
| `--test_root` | 测试数据根目录（内含多子目录，各有 `receptor.pdb`） |
| `--support_map` | 测试 ID → support 肽 PDB 列表的 JSON |
| `--outdir` | 输出根目录（每蛋白子目录含 `rank*_peptide.pdb`、`summary.json`、`topN.fasta`） |
| `--num_peptides_per_protein` | 每个蛋白生成并排序保留的条数 |
| `--max_pep_len` | 与生训练一致为宜 |
| `--d_model` / `--T` | 需与训练时结构一致 |
| `--cpu` | 仅 CPU 推理 |

输出默认按判别器相关分数排序，详见各 `summary.json`。
