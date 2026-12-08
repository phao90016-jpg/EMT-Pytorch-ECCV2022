# -*- coding: utf-8 -*-
"""DNN-in-the-loop 演示：端侧 SR 算力约束下的有效 FSR。

**这是一个独立脚本，不修改 sl/ 的任何现有文件，也不改动已有结果。**

做法：
  1. 按 sl/traffic.py 的同一套帧模型生成到达时刻（16.667 ms + N(0,2ms) 抖动）；
  2. UE 端建一个 SR 串行服务队列，服务时间 T_sr（可实测，也可指定）；
  3. 排队积压超过一个帧间隔就丢帧（保持时延有界），
     统计"能处理"的帧比例 = 有效 FSR。

判据说明：丢掉的是**积压太久**的帧，不是"完成时刻超预算"的帧。
当 T_sr > 帧间隔时，每处理一帧积压增加 (T_sr - 间隔)，所以会周期性丢帧，
稳态吞吐 = 1/T_sr —— 这就是有效 FSR 的上限。

用法：
  python demo_dnn_fsr.py                 # 用实测 T_sr（M1/ESPCN/GPU 三档）
  python demo_dnn_fsr.py --tsr 16.0      # 指定服务时间（ms）
  python demo_dnn_fsr.py --real 10       # 真跑 10 帧推理，实测 T_sr 再用

为什么"服务时间"就够了：DNN 对 FSR 的影响只通过服务时间体现
（画质不影响帧是否按时到达），所以这个模型对 FSR 是充分的。
"""
import argparse
import json
import os
import sys
import time

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
REPO = os.path.dirname(os.path.dirname(HERE))          # EMT-Pytorch-ECCV2022
FPS = 60.0
FRAME_INTERVAL_MS = 1000.0 / FPS
PDB_MS = 10.0

# 实测服务时间（docs/07）：名字 -> ms
MEASURED = {
    "GPU M1（文档记录值）": 20.6,
    "CPU ESPCN 默认档": 886.0,
    "CPU M1 (EDSR 8x9)": 1012.0,
}


def arrivals(n_frames, rng):
    """按 traffic.py 的模型生成到达时刻（ms）：16.667 + N(0,2ms)，截断 ±4ms。"""
    gaps = np.clip(rng.normal(0.0, 2.0, size=n_frames), -4.0, 4.0) + FRAME_INTERVAL_MS
    return np.cumsum(gaps)


def run_queue(arr, t_sr_ms, max_latency_ms=None):
    """UE 端串行 SR 队列：排队太久就丢帧，保持时延有界。

    判据是**排队时延**（start - arrive），不是完成时刻：
    只要轮到自己时还没积压超过 max_latency，就处理这一帧；
    否则丢弃、继续看下一帧（等价于"只处理最新帧"）。

    当 T_sr > 帧间隔时，每处理一帧积压就增加 (T_sr - 间隔)，
    所以会周期性丢帧，稳态吞吐 = 1/T_sr —— 这就是有效 FSR。

    返回 (处理帧数, 总帧数, 平均端到端时延 ms, 丢弃数)。
    """
    if max_latency_ms is None:
        max_latency_ms = FRAME_INTERVAL_MS
    t_free = 0.0
    ok = 0
    dropped = 0
    lats = []
    for a in arr:
        start = max(a, t_free)
        if start - a > max_latency_ms:      # 积压太多 -> 丢，等下一帧
            dropped += 1
            continue
        finish = start + t_sr_ms
        lats.append(finish - a)
        ok += 1
        t_free = finish
    return ok, len(arr), (float(np.mean(lats)) if lats else 0.0), dropped


def real_latency(n_frames, h=540, w=960):
    """真跑 n_frames 次 EDSR-M1 推理，返回平均单帧耗时（ms）。"""
    sys.path.insert(0, os.path.join(REPO, "src"))
    # src/model/edsr.py 在导入时会执行 `from option import args`，
    # 那会解析 sys.argv 并和我们自己的命令行打架，所以导入前先清空。
    saved_argv = sys.argv
    sys.argv = [saved_argv[0]]
    try:
        from types import SimpleNamespace
        import torch
        import model.edsr as edsr
    finally:
        sys.argv = saved_argv

    torch.set_num_threads(os.cpu_count() or 4)
    a = SimpleNamespace(n_resblocks=8, n_feats=9, scale=[2], segnum=1,
                        sidetuning=0, adafm_side=0, adafm=0, maml=0, use_maml=0,
                        rgb_range=255, n_colors=3, res_scale=0.1)
    net = edsr.make_model(a)
    net.eval()
    x = torch.randn(1, 3, h, w)
    times = []
    with torch.no_grad():
        net(x, 0)                                        # 预热
        for _ in range(n_frames):
            t0 = time.perf_counter()
            net(x, 0)
            times.append((time.perf_counter() - t0) * 1000.0)
    return float(np.mean(times)), float(np.std(times))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--tsr", type=float, default=None, help="指定服务时间 ms")
    ap.add_argument("--real", type=int, default=0, help="真跑 N 帧推理来实测 T_sr")
    ap.add_argument("--seconds", type=float, default=10.0, help="仿真时长（秒）")
    ap.add_argument("--seed", type=int, default=0)
    args = ap.parse_args()

    rng = np.random.default_rng(args.seed)
    n_frames = int(args.seconds * FPS)
    arr = arrivals(n_frames, rng)

    print("=" * 74)
    print("DNN-in-the-loop 演示：端侧 SR 算力约束下的有效 FSR")
    print("=" * 74)
    print("  帧率 %.0f fps | 帧间隔 %.3f ms | 网络 PDB %.1f ms | 时长 %.0f s（%d 帧）" % (
        FPS, FRAME_INTERVAL_MS, PDB_MS, args.seconds, n_frames))
    print("  注意：SR 的截止时间是**帧间隔 %.3f ms**，不是网络 PDB %.1f ms。" % (
        FRAME_INTERVAL_MS, PDB_MS))

    cases = dict(MEASURED)
    if args.real > 0:
        print("\n  真跑 %d 帧推理测 T_sr ..." % args.real, flush=True)
        mean_ms, std_ms = real_latency(args.real)
        print("  实测 T_sr = %.1f ± %.1f ms" % (mean_ms, std_ms), flush=True)
        cases = {"实测（%d 帧）" % args.real: mean_ms}
    if args.tsr is not None:
        cases = {"指定 %.1f ms" % args.tsr: args.tsr}
    cases["理想（恰好 60 FPS）"] = FRAME_INTERVAL_MS

    print("\n  %-24s %9s %8s %9s %10s %7s" % (
        "设备/模型", "T_sr(ms)", "处理帧", "有效FSR", "平均时延", "丢弃"))
    print("  " + "-" * 74)
    rows = []
    for name, t_sr in cases.items():
        ok, total, lat, dropped = run_queue(arr, t_sr)
        fsr = 100.0 * ok / total
        print("  %-24s %9.1f %8d %8.2f%% %8.1f ms %7d" % (
            name, t_sr, ok, fsr, lat, dropped))
        rows.append({"case": name, "t_sr_ms": round(t_sr, 2), "processed": ok,
                     "total": total, "fsr_pct": round(fsr, 3),
                     "mean_latency_ms": round(lat, 2), "dropped": dropped})

    print("\n  读法：有效 FSR = 能处理的帧 / 总帧数（处理不过来的丢掉）。")
    print("        理论上限 = 帧间隔/T_sr = 16.667/T_sr（当 T_sr > 16.667 时）。")
    print("        网络侧若本身有丢帧，再乘网络 FSR（见 docs/09）。")

    out = os.path.join(os.path.dirname(HERE), "results", "dnn_loop_demo.json")
    os.makedirs(os.path.dirname(out), exist_ok=True)
    json.dump({"fps": FPS, "pdb_ms": PDB_MS, "frames": n_frames, "cases": rows},
              open(out, "w", encoding="utf-8"), ensure_ascii=False, indent=1)
    print("\n  写入:", out)


if __name__ == "__main__":
    main()