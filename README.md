# DimASR Phase9 — Colab-native source

This directory is the only directory to publish as source. It contains no model weights, optimizer states, datasets, large migration archives or private credentials. Public dependencies download inside Colab. Original research, artifacts and Candidate8 stay intact on Mac.

Open `notebooks/DimASR_Colab_Phase9.ipynb` in Colab. Default Run All performs setup, integrity checks, CUDA inference-only environment verification and quota checks. **Training, evaluation, refitting and result publishing are disabled by default.** Enable the relevant notebook switch only after the environment passes.

## Source distribution

Create an empty **private** GitHub repository in your account. From this source directory:

```bash
git init -b main
git add .
git commit -m "Prepare Colab-native Phase9 source and verified provenance"
git remote add origin https://github.com/YOUR_ACCOUNT/dimasr-phase9.git
git push -u origin main
git rev-parse HEAD
```

Use your own Git identity/authentication. Paste the approved HTTPS repository URL and the full commit SHA into the notebook. It clones the repository and checks out that exact commit. No repository has been published by Codex. Prefer the private repository because the grouped protocol and research results are project-specific.

For a later approved code update, commit/push on Mac and use its new SHA in Colab. The notebook fetches only when explicitly configured with that new SHA. Changes to frozen source/configuration prevent exact recovery of an old run; preserve that run and use a new namespace instead of silently adopting it.

## Public models and train/dev data

- XLM-R: `FacebookAI/xlm-roberta-base` at `e73636d4f797dec63c3081bb6ed5c7b0bb3f2089`.
- mDeBERTa: `microsoft/mdeberta-v3-base` at `a0484667b22365f84929a935b5e50a51f71f159d`.
- Twenty exact training/development files: `DimABSA/DimABSA2026` at `bdc93be1224106ae7d3eb95739c02a76ed4ae8a1`.

`config/models.json` and `config/data_sources.json` record expected byte counts and SHA256 hashes from the existing project. Colab verifies revisions, hashes, IDs, annotation bytes and the exact historical grouped membership. Official dev is downloaded for reproducibility but is not used in this training-only selection protocol. Public weights and HF caches stay in `/content`, never Drive. Downloads have explicit timeouts and fail on unavailable or changed files; there is no alternate-dataset substitution.

mDeBERTa's original compiled SentencePiece normalizer is restored during fast-tokenizer conversion. The generated tokenizer must match the original verified SHA256, all original vocabulary IDs and pair-aspect checks before training. The pinned environment includes the protobuf version used for that conversion.

## Small missing assets — 823KB total

Upload **only `DimASR_small_baseline_inputs.zip`** from the migration folder to:

`MyDrive/DimASR_Phase9_NATIVE/bootstrap/DimASR_small_baseline_inputs.zip`

This is823,048bytes, containing the original220,281-byte Candidate8 ZIP plus the ten existing sanitized test-input files (2,145,368bytes uncompressed). It contains **no model weights and no test labels**. It is checksum-pinned in `config/small_assets.json`.

The archived provenance records original upstream test URLs but does not establish that those files are input-only. This workflow deliberately does not download them: fetching and stripping a possibly labeled test file would violate the no-test-label-download requirement. No public authorized URL for the exact sanitized derivatives or the privately generated Candidate8 ZIP has been verified. This small one-time handoff is the complete required missing set. If you later supply an approved URL for exactly this small bundle, the notebook can download it directly and verify the same SHA256.

Candidate8 SHA256: `599f50dc8df90b4690ca6fd7ee99a9d9b7885e7e2e604c2a1c3f94e31194dcef`. All ten member hashes are preserved in `config/candidate8.json`. No historical private neural checkpoint is needed to preserve its predictions. Candidate generation copies unaffected prediction files byte-for-byte and validates IDs, aspect ordering, ranges, serialization and ZIP integrity.

## Research scope and private checkpoint limitation

The existing Phase9 private Tatar fitting checkpoints cannot be recovered from any verified authorized online source. Exact Tatar-initialized transfer continuation is therefore unavailable in this source-only workflow. New native CUDA runs start from public weights in `outputs/phase9_cuda_native_v1`; they are **not resumed Mac experiments**.

Prepared comparisons use two-seed mDeBERTa opinion monolingual training against matched two-seed XLM-R HeadA controls on the exact existing grouped split. The default dataset is Ukrainian Restaurant, whose comparisons were unfinished. Russian monolingual/control results already exist in the historical project; do not rerun them casually. Russian is an explicit replication option only. Candidate8 Tatar is protected and excluded from new training here.

The old numeric gates and equal-weight seed ensemble remain fixed. No assessment chooses epochs, ensemble weights or calibration. The existing split has been studied before; report conditional intervals and avoid claiming an untouched independent holdout. A fresh CUDA monolingual cohort does not replace the missing monolingual-versus-transfer comparison. The production reserve remains `2026-12-01T16:59:00Z`; no new experiment starts after it.

## Drive limit and retention

The account is15GB total. This workflow has a **14GB project cap plus512MiB account reserve**, and checks the actual account usage through the authenticated Drive API before every publication. Existing unrelated account usage counts against actual free space. API/quota uncertainty fails closed; mounted filesystem capacity alone is not trusted.

`DRIVE_MODE="full"` retains one latest recoverable checkpoint (model, optimizer, scheduler, RNG) and the selected best inference checkpoint per active run. A fresh run needs about**9.4GB peak** headroom for safe replacement before the prior snapshot is retired. Source checkpoints use the existing `CheckpointStore` with actual inference-reload verification. Drive copies verify all file hashes and ownership; prior remote objects are retired only after the replacement is committed and checked. No original Mac artifact is deleted.

Completed runs retain their selected inference checkpoint and small evidence, so subsequent experiments may eventually reach the quota guard. The workflow stops safely instead of accumulating unlimited checkpoints. If full recovery and best cannot fit, choose an explicit tradeoff **before long training**:

- Set `DRIVE_MODE="best_only"` to retain selected inference and small results, while optimizer/RNG recovery stays in the volatile runtime. About2.4GB replacement headroom is needed per active run. Runtime loss then requires a separately named fresh run; it is not exact resumption.
- Preserve the full policy and free space or explicitly retire an already-evaluated native comparison checkpoint after exporting verified predictions. Automatic deletion of completed comparison models is not enabled.

No complete environment, HF cache, public pretrained weights or all historical checkpoints are copied to Drive. Unknown staging files and failed writes are retained for inspection. File quotas are conservative; if other applications concurrently fill Drive, the copy can still fail, leaving the last committed snapshot intact.

## Results collaboration, without polling

The notebook saves logs, epoch metrics, selection/assessment tables, plots, configurations and executed notebook snapshots to Drive. Outputs remain embedded in the saved notebook; no output-stripping hook is configured. For expensive runs the script writes persistent logs, saves checkpoints at the frozen intervals and prints its saved log once it finishes.

After execution, set `PUBLISH_RESULTS=True` explicitly and run the publishing cell. A short-lived Git token can be entered with hidden input; it is not written into the remote URL, notebook or repository. `result_sync.py` stages only small evidence (32MiB per file,64MiB per batch) in a separate clone, creates a new `results/colab-...` branch, pushes and verifies the remote commit. No checkpoint tensors are published. Publication is **not claimed until that remote check succeeds**.

On Mac, inspect one completed result branch:

```bash
git fetch origin results/colab-TIMESTAMP
# Creates a separate checkout for Codex to read; it does not overwrite source.
git worktree add ../colab-results FETCH_HEAD
```

There is no monitoring loop or repeated manual ZIP download. Automatic result publication is untested until the user provides a repository and executes it in Colab. No competition upload is performed.

## Local validation scope

Codex performed static source/import checks, manifest and small-asset integrity checks, group-membership comparison against the existing project, and nbformat validation. No public model/data was downloaded to Mac, no ML model was run, and no CUDA result or remote Git publication is claimed. Historical executed notebook cells are retained and labelled as historical; new setup cells remain unexecuted until Colab runs them.
