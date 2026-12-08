# -*- coding: utf-8 -*-
"""DNN-in-the-loop 演示：RTSR（LD 帧 + 模型更新流）在端侧算力约束下的有效 FSR。

**独立脚本，不修改 sl/ 的任何现有文件，也不改动已有结果。**

模型：
  - 视频帧：60 fps，帧间隔 16.667 ms + N(0,2ms) 抖动（与 traffic.py 一致）；
  - 模型更新流：每 6 s 一次 530 KB（论文值），可设置丢失概率与传输时延；
  - UE 端：拿到模型才能超分。有模型时串行 SR（服务时间 T_sr），
    无模型时直接显示 LD 帧（不耗算力，但画质低）。

判据：排队积压超过一个帧间隔就丢帧（保持时延有界）。
      有效 FSR = 能按时显示的帧 / 总帧数。

论文 II-C 的说法："if one of SR models is not successfully received,
UE can still watch the low-quality frame without SR enhancement"——
所以模型缺失只降画质、不降 FSR。本脚本把这一点显式建模并量化。

用法：
  python demo_dnn_fsr.py                          # 三档实测 T_sr
  python demo_dnn_fsr.py --real 6                 # 真跑 6 帧推理测 T_sr
  python demo_dnn_fsr.py --model-loss 0.5         # 一半模型更新丢失
  python demo_dnn_fsr.py --tsr 12                 # 指定服务时间
"""
import argparse
import json
import os
import sys

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
REPO = os.path.dirname(os.path.dirname(HERE))
FPS = 60.0
FRAME_INTERVAL_MS = 1000.0 / FPS
PDB_MS = 10.0
MODEL_INTERVAL_S = 6.0
MODEL_KB = 530

MEASURED = {
    "GPU M1（文档记录值）": 20.6,
    "CPU ESPCN 默认档": 886.0,
    "CPU M1 (EDSR 8x9)": 1012.0,
}


def arrivals(n_frames, rng):
    """按 traffic.py 的模型生成到达时刻（ms）。"""
    gaps = np.clip(rng.normal(0.0, 2.0, size=n_frames), -4.0, 4.0) + FRAME_INTERVAL_MS
    return np.cumsum(gaps)


def model_arrivals(seconds, loss, rng):
    """模型更新流的到达时刻（ms）。丢失的直接不出现。"""
    out = []
    t = 0.0
    while t <= seconds:
        if rng.random() >= loss:
            out.append(t * 1000.0)
        t += MODEL_INTERVAL_S
    return out


def run(arr, t_sr_ms, models_ms, max_latency_ms=None):
    """串行队列 + 模型可用性。返回统计字典。"""
    if max_latency_ms is None:
        max_latency_ms = FRAME_INTERVAL_MS

    t_free = 0.0
    shown = 0          # 按时显示的帧
    dropped = 0
    sr_frames = 0      # 走了超分的帧
    lats = []
    mi = 0             # 下一个模型更新的下标
    have_model = False

    for a in arr:
        while mi < len(models_ms) and models_ms[mi] <= a:
            have_model = True
            mi += 1
        start = max(a, t_free)
        if start - a > max_latency_ms:
            dropped += 1
            continue
        cost = t_sr_ms if have_model else 0.0
        finish = start + cost
        lats.append(finish - a)
        shown += 1
        if have_model:
            sr_frames += 1
        t_free = finish

    n = len(arr)
    return {
        "shown": shown, "total": n,
        "fsr_pct": round(100.0 * shown / n, 3),
        "sr_pct": round(100.0 * sr_frames / n, 3),
        "dropped": dropped,
        "mean_latency_ms": round(float(np.mean(lats)) if lats else 0.0, 2),
    }


def real_latency(n_frames, h=540, w=960):
    sys.path.insert(0, os.path.join(REPO, "src"))
    saved = sys.argv
    sys.argv = [saved[0]]
    try:
        from types import SimpleNamespace
        import torch
        import model.edsr as edsr
    finally:
        sys.argv = saved

    torch.set_num_threads(os.cpu_count() or 4)
    a = SimpleNamespace(n_resblocks=8, n_feats=9, scale=[2], segnum=1,
                        sidetuning=0, adafm_side=0, adafm=0, maml=0, use_maml=0,
                        rgb_range=255, n_colors=3, res_scale=0.1)
    net = edsr.make_model(a); net.eval()
    x = torch.randn(1, 3, h, w)
    ts = []
    import time
    with torch.no_grad():
        net(x, 0)
        for _ in range(n_frames):
            t0 = time.perf_counter(); net(x, 0); ts.append((time.perf_counter()-t0)*1000)
    return float(np.mean(ts)), float(np.std(ts))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--tsr", type=float, default=None)
    ap.add_argument("--real", type=int, default=0)
    ap.add_argument("--seconds", type=float, default=10.0)
    ap.add_argument("--model-loss", type=float, default=0.0,
                    help="模型更新丢失概率（0=全达，1=全丢）")
    ap.add_argument("--sweep", type=str, default=None,
                    help="扫参：逗号分隔的 T_sr 列表（ms），如 5,10,15,20,30")
    ap.add_argument("--seed", type=int, default=0)
    args = ap.parse_args()

    rng = np.random.default_rng(args.seed)
    n = int(args.seconds * FPS)
    arr = arrivals(n, rng)
    models = model_arrivals(args.seconds, args.model_loss, rng)

    print("=" * 82)
    print("RTSR + DNN-in-the-loop：端侧算力与模型更新对有效 FSR 的影响")
    print("=" * 82)
    print("  视频 %.0f fps（间隔 %.3f ms）| 网络 PDB %.1f ms | 时长 %.0f s（%d 帧）" % (
        FPS, FRAME_INTERVAL_MS, PDB_MS, args.seconds, n))
    print("  模型更新：每 %.0f s 一次 %d KB，丢失概率 %.0f%% -> 本次到达 %d 次" % (
        MODEL_INTERVAL_S, MODEL_KB, args.model_loss*100, len(models)))
    print("  判据：SR 截止时间 = 帧间隔 %.3f ms（不是网络 PDB）" % FRAME_INTERVAL_MS)

    cases = dict(MEASURED)
    if args.real > 0:
        print("\n  真跑 %d 帧推理测 T_sr ..." % args.real, flush=True)
        m, sd = real_latency(args.real)
        print("  实测 T_sr = %.1f ± %.1f ms" % (m, sd), flush=True)
        cases = {"实测（%d 帧）" % args.real: m}
    if args.tsr is not None:
        cases = {"指定 %.1f ms" % args.tsr: args.tsr}
    cases["理想（恰好 60 FPS）"] = FRAME_INTERVAL_MS

    if args.sweep:
        vals = [float(x) for x in args.sweep.split(",")]
        print("\n  %8s %9s %10s %10s" % ("T_sr(ms)", "有效FSR", "超分覆盖", "平均时延"))
        print("  " + "-" * 42)
        rows = []
        for t in vals:
            r = run(arr, t, models)
            print("  %8.1f %8.2f%% %9.1f%% %7.1f ms" % (
                t, r["fsr_pct"], r["sr_pct"], r["mean_latency_ms"]))
            rows.append({"t_sr_ms": t, **r})
        print("\n  读法：T_sr 越过 16.667 ms 后，FSR 与超分覆盖同步下滑；")
        print("        两者相等是因为有模型时一律走超分（不做降级）。")
        out = os.path.join(os.path.dirname(HERE), "results", "dnn_loop_sweep.json")
        json.dump({"fps": FPS, "frames": n, "model_loss": args.model_loss,
                   "sweep": rows}, open(out, "w", encoding="utf-8"),
                  ensure_ascii=False, indent=1)
        print("\n  写入:", out)
        return

    print("\n  %-22s %8s %8s %9s %10s %8s" % (
        "设备/模型", "T_sr(ms)", "显示帧", "有效FSR", "超分覆盖", "平均时延"))
    print("  " + "-" * 78)
    rows = []
    for name, t in cases.items():
        r = run(arr, t, models)
        print("  %-22s %8.1f %8d %8.2f%% %9.1f%% %7.1f ms" % (
            name, t, r["shown"], r["fsr_pct"], r["sr_pct"], r["mean_latency_ms"]))
        rows.append({"case": name, "t_sr_ms": round(t, 2), **r})

    print("\n  读法：")
    print("    有效FSR  = 能按时显示的帧 / 总帧数（丢帧来自算力不足）")
    print("    超分覆盖 = 实际走了超分的帧占比（无模型时显示 LD，不耗算力）")
    print("    理论上限 = 帧间隔/T_sr（T_sr > 16.667 时）")

    out = os.path.join(os.path.dirname(HERE), "results", "dnn_loop_demo.json")
    os.makedirs(os.path.dirname(out), exist_ok=True)
    json.dump({"fps": FPS, "pdb_ms": PDB_MS, "frames": n,
               "model_interval_s": MODEL_INTERVAL_S, "model_kb": MODEL_KB,
               "model_loss": args.model_loss, "models_arrived": len(models),
               "cases": rows}, open(out, "w", encoding="utf-8"),
              ensure_ascii=False, indent=1)
    print("\n  写入:", out)


if __name__ == "__main__":
    main()