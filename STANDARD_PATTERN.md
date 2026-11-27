# The Standard Pattern

A fixed operating pattern for running image-generation jobs on Kaggle's free
GPU notebooks — designed so that **the human's job never changes**: upload
one notebook, flip two switches, press one button, walk away.

Battle-tested over dozens of runs. Every rule below exists because something
broke without it.

## The four fixed parts

### 1. A versioned runner, hosted at a fixed URL

`run_job.py` (this repo) is the only code that runs inside the notebook. It
is hosted at a stable address (any static host you control), and the
notebook **pins its SHA-256**. Improvements ship as a new version
(`run_job_v2.py`, `v3.py`, …); old notebooks keep working forever.

### 2. Six stages, always in the same order

1. **Environment check** — verify a GPU exists; if not, stop in seconds
   before downloading anything.
2. **Install dependencies** — from the job package's list (or the built-in
   default).
3. **Load the model** — GGUF weights are downloaded to local disk first,
   then loaded; architecture config is taken explicitly from the official
   base-model repo (two production failures taught us not to guess this).
4. **Generate** — smoke mode first: exactly one small image to prove the
   whole chain. Full mode: one image at a time; a single failure never
   aborts the batch.
5. **Score (optional)** — runs in an isolated subprocess; a scoring crash
   never costs you the generated images.
6. **Package** — outputs + full run log + the job record, zipped as one
   file. The human downloads exactly one file.

Every output image passes a **sanity gate** (file size + pixel standard
deviation + pure-black fraction). This catches the nastiest silent failure
in diffusion pipelines: VAE decode overflow turning NaN into a uniform
black PNG that "succeeded".

### 3. The notebook always has exactly 4 cells

1. Markdown — what this job is, the two pinned URLs + SHA-256 values.
2. Setup — download the runner and the job package, verify hashes.
3. Smoke — run the runner in `--smoke` mode.
4. Full — run the runner for real.

A new job changes **only** the two URLs and two hashes in cell 1–2.
Nothing else. Ever.

### 4. Fixed status markers

The runner prints exactly these, and both the human and any automation
judge the run by them alone:

- `SMOKE_OK` — the smoke image passed the sanity gate.
- `DONE_OK` — the full run finished and the zip is ready.
- `FAIL_<stage>` — something broke; the stage name says where.

Error reports are the **last 10 lines of the log, as text** — never
screenshots.

## The job package

A job is a zip containing `job.json`, the source images, and an optional
scoring script. `job.json` fields (see `job.example.json`):

| field | meaning |
|---|---|
| `job_name`, `output_zip` | naming |
| `model.base` | HF repo of the official base model (config source) |
| `model.gguf_repo`, `model.gguf_file` | GGUF weights location |
| `pip` | extra packages to install |
| `steps`, `true_cfg`, `sizes` | generation parameters |
| `negative_prompt` | shared negative prompt |
| `sources` | source image filenames inside the package |
| `jobs[]` | one entry per output: `{out, seed, src, prompt}` |
| `scoring` | optional `{script, groups}` |

## Pre-flight checklist (before handing a job to a human)

- [ ] `python3 -m py_compile run_job.py` passes.
- [ ] `run_job.py --job <unpacked job dir> --selfcheck` passes.
- [ ] The hosted runner/job files' SHA-256 (fetched over HTTP) match the
      values pinned in the notebook.
- [ ] GGUF filename and base-repo config paths verified against the
      official repos — never from memory.

The point of the checklist: **the human is never your test pilot.** If the
smoke gate fails, it fails on your side first.
