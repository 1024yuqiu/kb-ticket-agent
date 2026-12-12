r"""部署步骤自检：在环境已装好（两个虚拟环境、模型已下载）的前提下，按 deploy/README.md 的顺序把服务与数据这几步
从头走一遍，每步不过就停，最后关掉自己起的向量服务。不建虚拟环境、不下载模型、不写 /etc 下的环境文件。

用法（在仓库根目录，用主线虚拟环境跑；--embed-python 指 deploy/.venv 的解释器）：
    python deploy/selfcheck.py --embed-python deploy/.venv/bin/python
    python deploy/selfcheck.py --embed-python deploy\.venv\Scripts\python.exe --port 8091 --with-eval --out-dir <目录>

步骤：
1. 模型文件 SHA-256 校验（fetch_model.py --verify）；
2. 起 embed_server（本次随机生成令牌，只放进子进程环境变量，不落盘），等它打印 READY；记加载后 RSS；
3. 接口契约核对（check_contract.py，含令牌校验）；
4. 重建部署索引（rebuild_index.py），期间每 0.2 秒读一次服务 /healthz 的 RSS，记推理时 RSS 最高值与进程峰值；
5. 部署冒烟（smoke_deploy.py：真实 MCP + 小模型 + 问答模型）；
6. 可选 --with-eval：20 题抽测（eval_sample.py），同样记推理时 RSS；
7. 关服务，确认端口已释放。
--out-dir 给了就把各步输出与 RSS 摘要（selfcheck.json）写进去。退出码 0 表示全部步骤通过。
"""

from __future__ import annotations

import argparse
import json
import os
import secrets
import socket
import subprocess
import sys
import threading
import time
from pathlib import Path

import httpx

ROOT = Path(__file__).resolve().parents[1]
DEPLOY = ROOT / "deploy"
STEP_TIMEOUT_S = 1800


class Sampler:
    """后台轮询 /healthz，记 RSS 最高值。"""

    def __init__(self, url: str) -> None:
        self.url, self.max_rss, self.samples = url, 0.0, 0
        self._stop = threading.Event()
        self._t = threading.Thread(target=self._loop, daemon=True)

    def _loop(self) -> None:
        with httpx.Client(timeout=5, trust_env=False) as http:
            while not self._stop.is_set():
                try:
                    rss = http.get(self.url).json().get("rss_mb") or 0.0
                    self.max_rss, self.samples = max(self.max_rss, rss), self.samples + 1
                except (httpx.HTTPError, ValueError):
                    pass
                self._stop.wait(0.2)

    def __enter__(self) -> "Sampler":
        self._t.start()
        return self

    def __exit__(self, *exc: object) -> None:
        self._stop.set()
        self._t.join()


def health(url: str) -> dict:
    with httpx.Client(timeout=5, trust_env=False) as http:
        return http.get(url).json()


def main(argv: list[str] | None = None) -> int:
    if hasattr(sys.stdout, "reconfigure"):
        sys.stdout.reconfigure(encoding="utf-8")
    parser = argparse.ArgumentParser(description="部署步骤自检")
    parser.add_argument("--embed-python", type=Path, required=True, help="装了 requirements-embed.txt 的解释器")
    parser.add_argument("--port", type=int, default=8090)
    parser.add_argument("--with-eval", action="store_true", help="另跑 20 题抽测（真调问答模型）")
    parser.add_argument("--out-dir", type=Path, help="各步输出与摘要写到这里")
    args = parser.parse_args(argv)
    out_dir = args.out_dir.resolve() if args.out_dir else None
    if out_dir:
        out_dir.mkdir(parents=True, exist_ok=True)
    base = f"http://127.0.0.1:{args.port}"
    token = secrets.token_urlsafe(24)
    env = dict(os.environ, KBTA_EMBED_SERVER_TOKEN=token, KBTA_EMBED_SERVER_PORT=str(args.port),
               PYTHONIOENCODING="utf-8", PYTHONUNBUFFERED="1")
    summary: dict = {"port": args.port, "steps": []}

    def step(name: str, cmd: list[str], sample: bool = False) -> bool:
        print(f"\n===== {name} =====", flush=True)
        t0 = time.monotonic()
        sampler = Sampler(f"{base}/healthz") if sample else None
        if sampler:
            sampler.__enter__()
        try:
            proc = subprocess.run(cmd, cwd=ROOT, env=env, capture_output=True, text=True, encoding="utf-8",
                                  timeout=STEP_TIMEOUT_S)
        except subprocess.TimeoutExpired as exc:
            proc = subprocess.CompletedProcess(cmd, 124, exc.stdout or "", (exc.stderr or "") +
                                               f"\n超过 {STEP_TIMEOUT_S} 秒未结束，已中止\n")
        finally:
            if sampler:
                sampler.__exit__()
        print(proc.stdout, end="")
        if proc.stderr.strip():
            print(proc.stderr, end="")
        rec = {"name": name, "rc": proc.returncode, "seconds": round(time.monotonic() - t0, 1)}
        if sampler:
            rec["max_sampled_rss_mb"] = sampler.max_rss
            rec["rss_samples"] = sampler.samples
            rec["health_after"] = health(f"{base}/healthz")
            print(f"[RSS] {name}：推理期间采样最高 {sampler.max_rss} MB（{sampler.samples} 次采样），"
                  f"进程峰值 {rec['health_after'].get('peak_rss_mb')} MB，结束后 {rec['health_after'].get('rss_mb')} MB")
        if out_dir:
            (out_dir / f"step-{name.split()[0]}.log").write_text(
                proc.stdout + proc.stderr, encoding="utf-8")
        summary["steps"].append(rec)
        return proc.returncode == 0

    py = sys.executable
    embed_py = str(args.embed_python)
    ok = step("1 模型文件校验", [embed_py, str(DEPLOY / "fetch_model.py"), "--verify"])
    server = None
    server_log = (out_dir / "embed_server.log") if out_dir else None
    log_fh = None
    try:
        if ok:
            print("\n===== 2 起 embed_server =====", flush=True)
            with socket.socket() as s:
                if s.connect_ex(("127.0.0.1", args.port)) == 0:
                    print(f"端口 {args.port} 已被占用，停")
                    return 1
            log_fh = server_log.open("w", encoding="utf-8") if server_log else subprocess.DEVNULL
            server = subprocess.Popen([embed_py, str(DEPLOY / "embed_server.py")], cwd=ROOT, env=env,
                                      stdout=log_fh, stderr=subprocess.STDOUT)
            t0 = time.monotonic()
            ready = False
            while time.monotonic() - t0 < 120 and server.poll() is None:
                try:
                    if health(f"{base}/healthz").get("ok"):
                        ready = True
                        break
                except (httpx.HTTPError, ValueError):
                    pass
                time.sleep(0.3)
            if not ready:
                print(f"embed_server 没有就绪（退出码 {server.poll()}）")
                ok = False
            else:
                h = health(f"{base}/healthz")
                summary["loaded"] = {"seconds_to_ready": round(time.monotonic() - t0, 1), **h}
                print(f"就绪用时 {summary['loaded']['seconds_to_ready']} 秒；加载后 RSS {h['rss_mb']} MB，"
                      f"峰值 {h['peak_rss_mb']} MB")
        ok = ok and step("3 接口契约核对", [py, str(DEPLOY / "check_contract.py"), "--embed-url", f"{base}/v1"])
        ok = ok and step("4 重建部署索引", [py, str(DEPLOY / "rebuild_index.py"), "--embed-url", f"{base}/v1"]
                         + (["--summary-json", str(out_dir / "rebuild-summary.json")] if out_dir else []), sample=True)
        ok = ok and step("5 部署冒烟", [py, str(DEPLOY / "smoke_deploy.py"), "--embed-url", f"{base}/v1"], sample=True)
        if ok and args.with_eval:
            target = (out_dir / "eval-sample.json") if out_dir else Path(os.devnull)
            ok = step("6 20 题抽测", [py, str(DEPLOY / "eval_sample.py"), "--embed-url", f"{base}/v1",
                                    "--out", str(target)], sample=True)
        if server is not None and server.poll() is None:
            summary["final"] = health(f"{base}/healthz")
    finally:
        if server is not None:
            print("\n===== 7 关服务 =====")
            server.terminate()
            try:
                server.wait(timeout=20)
            except subprocess.TimeoutExpired:
                server.kill()
                server.wait()
            # Windows 上 venv 的 python.exe 可能是启动器、真解释器是它的子进程，退出要等一会儿：最多等 15 秒
            freed = False
            for _ in range(50):
                with socket.socket() as s:
                    if s.connect_ex(("127.0.0.1", args.port)) != 0:
                        freed = True
                        break
                time.sleep(0.3)
            print(f"服务已退出（退出码 {server.returncode}），端口{'已释放' if freed else '仍被占用'}")
            summary["server_exit"] = server.returncode
        if log_fh not in (None, subprocess.DEVNULL):
            log_fh.close()
            ok = ok and freed
    summary["ok"] = ok
    if out_dir:
        (out_dir / "selfcheck.json").write_text(json.dumps(summary, ensure_ascii=False, indent=2), encoding="utf-8")
    print(f"\n部署自检：{'全部通过' if ok else '未通过'}")
    return 0 if ok else 1


if __name__ == "__main__":
    sys.exit(main())
