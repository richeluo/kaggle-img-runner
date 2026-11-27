#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
KAGGLE-IMG-RUNNER v4 —— Kaggle 图片任务标准运行器（结构定版，不得随单更改）

v2 改动（2026-11-17，针对 11-16 冒烟失败）：
  根因：fp16 VAE 解码在低步数下溢出成 NaN，diffusers 转 uint8 时报
  "invalid value encountered in cast"，存出均匀黑图，旧冒烟闸只报「文件太小」。
  修复：VAE 解码改 fp32；冒烟 4 步→8 步（废图自动再试 12 步一次）；
  冒烟与全量都用「文件大小＋像素标准差」双重验图，废图按失败记、绝不悄悄算成功。
  六阶段顺序与固定标记词不变。

v3 改动（2026-11-17，针对 v2 冒烟实测新错）：
  v2 只把 VAE 本体抬到 fp32，管线喂入的潜变量仍是 fp16，解码第一层报
  "Input type (c10::Half) and bias type (float) should be the same"。
  v3 在 vae.decode 入口把潜变量一并转 fp32，两边对齐后再解码；其余不变。

v4 改动（2026-11-17，diffusers 源码核实后重构）：
  v3 实测仍报同一错。查 diffusers 官方源码 pipeline_qwenimage_edit_plus 定版：
  管线在 prepare_latents 里把输入图强制转 fp16 再喂 vae.encode——fp32 的 VAE
  是在「编码」第一层撞车，根本走不到解码（解码前管线本就 latents.to(vae.dtype)）。
  v4 改两段式：VAE 全程 fp16 跑管线 output_type="latent"（编码路径与 v1 一致），
  拿到潜变量后单独把 VAE 抬 fp32、用管线自己的 _unpack_latents 与 config 的
  mean/std 反归一化解码，再放回 fp16。两个坑（v1 解码 NaN、v2/v3 编码撞车）都绕开。
v5 改动（2026-11-17，针对 v4 冒烟实测新错）：
  v4 本（a test notebook）去噪跑完 12/12 步后在解码那一刻爆显存：
  "OutOfMemoryError: Tried to allocate 16.00 MiB. GPU 0 has a total capacity
  of 14.56 GiB of which 6.81 MiB is free ... 14.30 GiB is allocated by
  PyTorch"。去噪本身能跑满，说明显存是被去噪后仍驻留 GPU 的模型占满
  （GGUF 主干约 12GB，model_cpu_offload 没把它卸回 CPU），fp32 的 VAE
  再往上叠，连 16 MiB 都挤不出来。v5 改解码路径：去噪仍在 GPU，
  解码改到 CPU 跑 fp32——VAE 先脱钩（去掉 CPU-offload 的 hook，
  否则 decode 会被 hook 又搬回 GPU）、潜变量挪到 CPU、fp32 解码、
  解完 VAE 放回 GPU fp16 备下一次编码。提示词、种子、尺寸、步数、
  保脸设置一个字没动。代价：每张解码慢 1-3 分钟（CPU 算），全量
  11 张多花约一刻钟到半小时；换来的是解码不再碰显存。

固定阶段（顺序永不变）：
  阶段一 环境自检：先查 GPU，没有 GPU 立刻停（不下载任何模型）
  阶段二 安装依赖：装 job.json 里列的包（缺省用内置清单）
  阶段三 加载模型：GGUF 先下载到本地再加载；架构配置显式取官方底座仓库
  阶段四 生成：冒烟模式只出一张小图验链路；全量模式逐张出，单张失败不中断
  阶段五 打分（可选）：job.json 里配了 scoring 才跑，子进程隔离，失败不影响出图
  阶段六 打包：产物＋运行日志＋任务记录打成一个 zip

固定标记（用户与助手都只认这几个词）：
  准备完成 / SMOKE_OK / DONE_OK / FAIL_<阶段名>

任务包（job 目录）内含 job.json + 源图 + 可选打分脚本。job.json 字段：
  job_name, output_zip,
  model: {base, gguf_repo, gguf_file},
  pip: [...], steps, true_cfg, sizes: [[w,h],...], negative_prompt,
  sources: [文件名...],
  jobs: [{out, seed, src, prompt}...],
  scoring: {script, groups: [{out, ref, pattern}...]}（可缺省）

用法：
  python run_job.py --job /kaggle/working/job            全量
  python run_job.py --job /kaggle/working/job --smoke    冒烟
  python run_job.py --job /kaggle/working/job --selfcheck 只查任务包，不加载模型
"""

import os

os.environ.setdefault("PYTORCH_CUDA_ALLOC_CONF", "expandable_segments:True")
os.environ.setdefault("TOKENIZERS_PARALLELISM", "false")

import json
import shutil
import subprocess
import sys
import time
import zipfile
from pathlib import Path

RUNNER_VERSION = "5"
DEFAULT_PIP = ["diffusers", "transformers", "accelerate", "gguf", "bitsandbytes", "safetensors"]

_LOG_FH = None


def log(msg):
    line = f"[runner] {msg}"
    print(line, flush=True)
    if _LOG_FH is not None:
        try:
            _LOG_FH.write(line + "\n")
            _LOG_FH.flush()
        except Exception:
            pass


def stage(name):
    log(f"=== 阶段：{name} ===")


def fail(stage_name, msg):
    log(f"失败（{stage_name}）：{msg}")
    print(f"FAIL_{stage_name}", flush=True)
    sys.exit(3)


def check_image_ok(path):
    """产物图是否真实成图：文件够大且像素有变化。返回 (ok, reason)。

    只看文件大小会漏判：VAE 解码溢出时 NaN 被转成 0，存出的是一张均匀黑图，
    PNG 压得很小——2026-11-16 的冒烟失败就是这么被拦下的，但当时的报错只说
    「文件太小」，没说清是废图。像素标准差直接量是不是废图。
    """
    from PIL import Image
    import statistics

    try:
        size = path.stat().st_size
        if size <= 10_000:
            return False, f"文件过小（{size} 字节）"
        im = Image.open(path).convert("L").resize((64, 96))
        px = list(im.getdata())
        sd = statistics.pstdev(px)
        if sd < 5.0:
            return False, f"像素几乎无变化（标准差 {sd:.1f}，疑似全黑/全白废图，VAE 解码溢出）"
        # NaN 转 uint8 后变成 0：局部溢出会在图里留下一大块纯黑，标准差未必看得出
        n = len(px)
        black_frac = sum(1 for v in px if v == 0) / n
        if black_frac > 0.5:
            return False, f"过半像素纯黑（{black_frac:.0%}），疑似解码溢出留下的坏块"
        return True, ""
    except Exception as e:
        return False, f"打不开产物图：{e}"



def run_and_decode(pipe, kwargs, width, height):
    """两段式生成（v5，CPU 解码版）：
    第一段：管线以 output_type="latent" 跑完编码＋去噪，VAE 保持 fp16
    （prepare_latents 把输入图转 fp16 喂 vae.encode，编码路径与 v1 一致）；
    第二段：解码改到 CPU 跑 fp32——v4 实测证明去噪后 GPU 只剩 6.81 MiB
    空闲（14.30 GiB 被驻留模型占满），GPU 解码连 16 MiB 都分不到。
    先把 VAE 的 CPU-offload hook 摘掉（不摘的话 vae.decode 一调就会被
    hook 又搬回 GPU），潜变量挪到 CPU，用管线自己的 _unpack_latents 拆包，
    按 vae.config 的 latents_mean/std 反归一化（lat*std+mean，与源码解码段
    等价），fp32 在 CPU 解码（tiling 仍开着，内存有界），再用管线自己的
    image_processor 后处理成 PIL；最后把 VAE 放回 GPU fp16，备下一次编码。
    返回 PIL.Image。"""
    import torch

    out = pipe(output_type="latent", **kwargs)
    latents = out.images
    log(f"去噪完成，解码前显存已用 {torch.cuda.memory_allocated() / 2**30:.2f} GiB（转 CPU 解码）")
    torch.cuda.empty_cache()
    vae = pipe.vae
    try:
        from accelerate.hooks import remove_hook_from_module
        remove_hook_from_module(vae)
    except Exception:
        # 兜底：accelerate 的 hook 挂在模块的 _hf_hook 上，直接摘掉
        try:
            hook = getattr(vae, "_hf_hook", None)
            if hook is not None:
                hook.detach_hook(vae)
                delattr(vae, "_hf_hook")
        except Exception:
            pass
    vae.to("cpu", torch.float32)
    try:
        lat = pipe._unpack_latents(latents.cpu(), height, width, pipe.vae_scale_factor)
        lat = lat.to(torch.float32)
        mean = torch.tensor(vae.config.latents_mean).view(1, vae.config.z_dim, 1, 1, 1).to(lat.device, lat.dtype)
        std = torch.tensor(vae.config.latents_std).view(1, vae.config.z_dim, 1, 1, 1).to(lat.device, lat.dtype)
        lat = lat * std + mean
        with torch.no_grad():
            img = vae.decode(lat, return_dict=False)[0][:, :, 0]
        return pipe.image_processor.postprocess(img, output_type="pil")[0]
    finally:
        vae.to("cuda", torch.float16)


def smoke_once(pipe, plus, image, prompt, seed, steps, true_cfg, negative, outdir):
    """跑一次冒烟，返回 (ok, reason)。不抛异常，失败原因写进 reason。"""
    import torch

    img = run_and_decode(pipe, dict(
        image=[image] if plus else image,
        prompt=prompt,
        negative_prompt=negative,
        num_inference_steps=steps,
        true_cfg_scale=true_cfg,
        width=512,
        height=768,
        generator=torch.Generator(device="cuda").manual_seed(seed),
    ), 512, 768)
    sp = outdir / "smoke_test.png"
    img.save(sp)
    return check_image_ok(sp)


# ============================== 模型与生成 ==============================


def build_pipe(model_cfg):
    import torch
    from diffusers import GGUFQuantizationConfig, QwenImageTransformer2DModel

    try:
        from diffusers import QwenImageEditPlusPipeline as EditPipeline
        plus = True
    except Exception:
        from diffusers import QwenImageEditPipeline as EditPipeline
        plus = False
    from transformers import BitsAndBytesConfig, Qwen2_5_VLForConditionalGeneration

    dtype = torch.float16  # T4 无 bf16 张量核，全程 fp16 更稳
    base = model_cfg["base"]

    # 先下载到本地再加载：from_single_file 直传完整 URL 会被新版 diffusers 误解析（2026-11-15 实测）
    from huggingface_hub import hf_hub_download

    log(f"下载 GGUF 主干 {model_cfg['gguf_file']}（首次较慢）...")
    gguf_path = hf_hub_download(repo_id=model_cfg["gguf_repo"], filename=model_cfg["gguf_file"])
    log(f"GGUF 已就位：{gguf_path}，加载中...")
    # 显式给 config：GGUF 仓库里没有 config.json，不给会乱拉别人的配置报 404（2026-11-15 实测）
    transformer = QwenImageTransformer2DModel.from_single_file(
        gguf_path,
        config=base,
        subfolder="transformer",
        quantization_config=GGUFQuantizationConfig(compute_dtype=dtype),
        torch_dtype=dtype,
    )

    log("加载文本编码器（4bit 量化）...")
    bnb_cfg = BitsAndBytesConfig(load_in_4bit=True, bnb_4bit_compute_dtype=dtype)
    text_encoder = Qwen2_5_VLForConditionalGeneration.from_pretrained(
        base,
        subfolder="text_encoder",
        quantization_config=bnb_cfg,
        torch_dtype=dtype,
    )

    log("组装管线（其余组件从官方仓库按需下载）...")
    pipe = EditPipeline.from_pretrained(
        base,
        transformer=transformer,
        text_encoder=text_encoder,
        torch_dtype=dtype,
    )
    pipe.enable_model_cpu_offload()  # GGUF 主干不支持逐层 offload，不要改 sequential
    try:
        pipe.vae.enable_tiling()
    except Exception:
        pass
    # v4：VAE 在管线内全程保持 fp16（见文件头 v4 说明）；fp32 只用于
    # generate()/smoke 的两段式解码阶段（run_and_decode 内临时抬升）。
    return pipe, plus


def generate(pipe, plus, image, prompt, seed, sizes, steps, true_cfg, negative):
    """生成一张；显存不足自动降分辨率档重试。返回 (PIL.Image, (w, h))。"""
    import torch

    last_err = None
    for (w, h) in sizes:
        try:
            gen = torch.Generator(device="cuda").manual_seed(seed)
            kwargs = dict(
                prompt=prompt,
                negative_prompt=negative,
                num_inference_steps=steps,
                true_cfg_scale=true_cfg,
                width=w,
                height=h,
                generator=gen,
            )
            kwargs["image"] = [image] if plus else image
            out = run_and_decode(pipe, kwargs, w, h)
            return out, (w, h)
        except RuntimeError as e:
            if "out of memory" in str(e).lower():
                log(f"显存不足 @ {w}x{h}，清空缓存后降一档重试...")
                torch.cuda.empty_cache()
                last_err = e
                continue
            raise
    raise RuntimeError(f"所有分辨率档位均显存不足：{last_err}")


# ============================== 主流程 ==============================


def parse_args(argv):
    job_dir = None
    smoke = "--smoke" in argv
    selfcheck = "--selfcheck" in argv
    if "--job" in argv:
        job_dir = argv[argv.index("--job") + 1]
    return job_dir, smoke, selfcheck


def main():
    global _LOG_FH
    job_arg, smoke, selfcheck = parse_args(sys.argv[1:])
    if not job_arg:
        print("FAIL_ARGS 缺少 --job <任务包目录>", flush=True)
        return 3
    job_dir = Path(job_arg)
    cfg_path = job_dir / "job.json"
    if not cfg_path.exists():
        print(f"FAIL_ARGS 任务包里没有 job.json：{cfg_path}", flush=True)
        return 3
    cfg = json.loads(cfg_path.read_text(encoding="utf-8"))
    job_name = cfg.get("job_name", "job")

    # ---------- 阶段一：环境自检 ----------
    base = Path("/kaggle/working") if Path("/kaggle/working").exists() else job_dir.parent
    outdir = base / f"{job_name}_output"
    outdir.mkdir(parents=True, exist_ok=True)
    _LOG_FH = open(outdir / "run_log.txt", "a", encoding="utf-8")
    log(f"KAGGLE-IMG-RUNNER v{RUNNER_VERSION} 启动，任务：{job_name}，模式：{'冒烟' if smoke else '全量'}")
    stage("环境自检")
    log(f"python: {sys.version.split()[0]}")
    missing = [n for n in cfg.get("sources", []) if not (job_dir / n).exists()]
    missing += [j["src"] for j in cfg.get("jobs", []) if not (job_dir / j["src"]).exists()]
    if missing:
        if selfcheck:
            print(f"SELFCHECK_FAIL 缺文件：{sorted(set(missing))}", flush=True)
            return 2
        fail("ENV", f"任务包缺源文件：{sorted(set(missing))}")
    log(f"任务包检查通过：{len(cfg.get('jobs', []))} 张待生成，源文件齐全")
    if selfcheck:
        print("SELFCHECK_OK（仅验证任务包，未加载模型）", flush=True)
        return 0

    import torch

    if not torch.cuda.is_available():
        fail("NO_GPU", "没有检测到 GPU！请在 Notebook 右侧 Settings 里把 Accelerator 设为 GPU T4 ×2 再运行")
    log(f"GPU 自检通过：{[torch.cuda.get_device_name(i) for i in range(torch.cuda.device_count())]}")

    # ---------- 阶段二：安装依赖 ----------
    stage("安装依赖")
    pkgs = cfg.get("pip", DEFAULT_PIP)
    log(f"安装/更新依赖：{' '.join(pkgs)}")
    r = subprocess.run([sys.executable, "-m", "pip", "install", "-q", "-U", *pkgs], check=False)
    if r.returncode != 0:
        log("警告：部分依赖安装返回非零，继续尝试（失败会在下一步暴露）")

    from PIL import Image

    src_images = {}
    for name in cfg.get("sources", []):
        src_images[name] = Image.open(job_dir / name).convert("RGB")
        log(f"源图 {name}：{src_images[name].size}")

    # ---------- 阶段三：加载模型 ----------
    stage("加载模型")
    t0 = time.time()
    pipe, plus = build_pipe(cfg["model"])
    log(f"管线就绪（Plus 管线：{plus}）")

    sizes = [tuple(s) for s in cfg.get("sizes", [[832, 1216], [768, 1152]])]
    steps = int(cfg.get("steps", 40))
    true_cfg = float(cfg.get("true_cfg", 4.0))
    negative = cfg.get("negative_prompt", "")

    # ---------- 阶段四：生成 ----------
    if smoke:
        stage("冒烟生成")
        j0 = cfg["jobs"][0]
        # v2：8 步起步（4 步的潜变量不收敛，更容易让 VAE 解码溢出），配 fp32 VAE。
        # 若仍出废图，自动再试一次 12 步；两次都废才停，并报清是废图而非笼统的「太小」。
        for attempt, n_steps in enumerate((8, 12), 1):
            log(f"冒烟生成：{j0['out']}（512×768，{n_steps} 步，第 {attempt} 次）...")
            try:
                ok, reason = smoke_once(
                    pipe, plus, src_images[j0["src"]], j0["prompt"], int(j0["seed"]),
                    n_steps, true_cfg, negative, outdir,
                )
            except Exception as e:
                ok, reason = False, f"生成抛错：{type(e).__name__}: {e}"
            if ok:
                log(f"SMOKE_OK 冒烟通过：加载与生成链路均已打通（{n_steps} 步，产物 smoke_test.png）")
                print("SMOKE_OK", flush=True)
                return 0
            log(f"冒烟第 {attempt} 次出废图：{reason}")
        fail("SMOKE", f"冒烟两次均出废图：{reason}。不是网络/下载问题，是生成本身溢出——把日志最后十行文字发给助手，不要截图")

    stage("全量生成")
    for name in cfg.get("sources", []):
        shutil.copy(job_dir / name, outdir / name)
    records = []
    jobs = cfg["jobs"]
    for idx, j in enumerate(jobs, 1):
        ts = time.time()
        try:
            img, (w, h) = generate(
                pipe, plus, src_images[j["src"]], j["prompt"], int(j["seed"]),
                sizes, steps, true_cfg, negative,
            )
            img.save(outdir / j["out"])
            ok, reason = check_image_ok(outdir / j["out"])
            if not ok:
                (outdir / j["out"]).unlink(missing_ok=True)
                raise RuntimeError(f"产物退化：{reason}")
            records.append((j, w, h, "OK"))
            log(f"完成 {idx}/{len(jobs)}：{j['out']}（{w}x{h}，耗时 {(time.time()-ts)/60:.1f} 分钟）")
        except Exception as e:
            log(f"失败 {idx}/{len(jobs)}：{j['out']} —— {type(e).__name__}: {e}（继续下一张）")
            records.append((j, "-", "-", f"失败：{type(e).__name__}: {e}"))
        finally:
            try:
                torch.cuda.empty_cache()
            except Exception:
                pass
    ok_count = sum(1 for r in records if r[3] == "OK")
    log(f"生成结束：{ok_count}/{len(jobs)} 张成功")

    # 任务记录存档
    rec_lines = [
        f"任务：{job_name}（KAGGLE-IMG-RUNNER v{RUNNER_VERSION}）",
        f"模型：{cfg['model']}",
        f"步数：{steps}，true_cfg：{true_cfg}，尺寸档：{sizes}",
        f"负面提示词：{negative}",
        "",
        "清单：",
    ]
    for (j, w, h, status) in records:
        rec_lines.append(f"- {j['out']}：种子 {j['seed']}，源图 {j['src']}，尺寸 {w}x{h}，状态 {status}")
        rec_lines.append(f"  提示词：{j['prompt']}")
    (outdir / "job_record.txt").write_text("\n".join(rec_lines), encoding="utf-8")
    shutil.copy(cfg_path, outdir / "job.json")

    # ---------- 阶段五：打分（可选） ----------
    scoring = cfg.get("scoring")
    if scoring:
        stage("打分")
        script = job_dir / scoring["script"]
        for g in scoring.get("groups", []):
            score_txt = outdir / g["out"]
            log(f"打分：{g['pattern']} 对 {g['ref']} ...")
            try:
                subprocess.run(
                    [sys.executable, str(script), str(outdir / g["ref"]),
                     str(outdir), str(score_txt), g["pattern"]],
                    check=False, timeout=1800,
                )
            except Exception as e:
                score_txt.write_text(f"打分未完成（不影响出图）：{type(e).__name__}: {e}\n", encoding="utf-8")

    # ---------- 阶段六：打包 ----------
    stage("打包")
    if _LOG_FH is not None:
        _LOG_FH.close()
        _LOG_FH = None
    zip_name = cfg.get("output_zip", f"{job_name}_output.zip")
    zip_path = base / zip_name
    with zipfile.ZipFile(zip_path, "w", zipfile.ZIP_DEFLATED) as z:
        for f in sorted(outdir.iterdir()):
            z.write(f, arcname=f.name)
    total_min = (time.time() - t0) / 60
    print(f"[runner] 全部完成，总耗时 {total_min:.1f} 分钟", flush=True)
    print(f"[runner] 结果压缩包：{zip_path}（{zip_path.stat().st_size/1e6:.1f} MB）—— 在 Kaggle 右侧 Output 里下载它", flush=True)
    print("DONE_OK", flush=True)
    return 0


if __name__ == "__main__":
    sys.exit(main())
