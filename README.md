# kaggle-img-runner

**A standard, never-changing way to run image-generation jobs on Kaggle's
free GPUs.** One versioned runner script + one job package + a 4-cell
notebook. The human workflow is always: *upload notebook → turn on GPU +
Internet → Save & Run All → download one zip.*

![screenshot](docs/screenshot.png)
*(TODO before launch: replace with a real screenshot — notebook cells +
a `DONE_OK` log tail.)*

## What's inside

| file | what it is |
|---|---|
| `run_job.py` | The runner (v5). Runs inside the Kaggle notebook; executes the six fixed stages and prints fixed status markers. |
| `STANDARD_PATTERN.md` | The full operating pattern: why the structure never changes, the job-package format, and the pre-flight checklist. |
| `job.example.json` | A complete example job definition. |

## The six stages

1. **Environment check** — no GPU, no run. Fails in seconds, not after a
   12 GB download.
2. **Install dependencies** — from the job package, or a sane default list.
3. **Load model** — GGUF weights downloaded locally first; architecture
   config taken explicitly from the official base repo.
4. **Generate** — smoke image first (one small image, sanity-checked),
   then the full batch, one failure never killing the rest.
5. **Score (optional)** — isolated subprocess, configured per job.
6. **Package** — outputs + logs + job record in a single zip.

Status is reported with fixed markers only: `SMOKE_OK`, `DONE_OK`,
`FAIL_<stage>`. Every generated image passes an anti-garbage gate
(file size + pixel variance + black-fraction) that catches silent VAE
decode overflows — the failure mode that otherwise ships you a folder of
black rectangles labelled "success".

## Usage

```bash
# inside the notebook (cells 3 and 4 do this for you)
python3 run_job.py --job /kaggle/working/job --smoke   # one test image
python3 run_job.py --job /kaggle/working/job           # full run

# on your own machine, before handing the job to anyone
python3 run_job.py --job ./job --selfcheck             # validate a job package
```

Host `run_job.py` and your job zips at any stable URLs you control, pin
their SHA-256 in the notebook, and never edit a published version —
release a new one. Details and rationale: [STANDARD_PATTERN.md](STANDARD_PATTERN.md).

## Who this is for

Anyone running repeated diffusion jobs (portraits, product shots, batch
illustrations) on free-tier Kaggle GPUs — especially anyone handing runs
to a non-technical helper, or to an AI assistant, and tired of every run
being improvised differently.

## Support / Pro

- ⭐ Star the repo if the pattern saves you a debugging session.
- 💖 GitHub Sponsors: *(link placeholder — add once Sponsors is enabled)*
- **Pro / done-for-you:** hosted runner + job-package preparation as a
  service (you send source images and prompts, you receive a ready-to-run
  notebook): *(link placeholder: Gumroad / contact)*.

## License

MIT — see `LICENSE`.

---

## 中文说明

**在 Kaggle 免费 GPU 上跑图片生成任务的标准模式：结构永远不变。** 一个带版本
号的运行器脚本 + 一个任务包 + 永远只有 4 格的 Notebook。人的动作永远只有：
上传 → 开 GPU 与联网两个开关 → Save & Run All → 下载一个 zip。

六个固定阶段：环境自检（无 GPU 秒停）→ 装依赖 → 加载模型（GGUF 先下本地、
架构配置显式取官方底座仓库）→ 生成（先冒烟一张、过验图闸才全量；验图闸用
文件大小＋像素标准差＋纯黑占比三重检查，专拦 VAE 解码溢出产生的"假成功黑图"）
→ 可选打分（子进程隔离）→ 打包（产物＋日志＋任务记录一个 zip）。状态只认固定
标记词 `SMOKE_OK` / `DONE_OK` / `FAIL_<阶段>`。

完整规范见 `STANDARD_PATTERN.md`，任务包示例见 `job.example.json`。
免费、MIT 开源；代备任务包/托管运行器的付费服务入口见上（占位）。
