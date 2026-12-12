# 部署件：本机小模型向量服务 + 部署用索引

给 2 核 2G 的 Linux 服务器长期运行用。向量模型从临时 Colab 会话里的 bge-m3（1024 维）换成本机常驻的
**bge-small-zh-v1.5（512 维，ONNX，onnxruntime CPU 推理）**，问答链路、切块、拒答判定都不改，
只是通过环境变量把向量端点和库指到本目录下的部署件。主线默认配置（仓库 `.env`、`data/`）一个字不动。

| 文件 | 作用 |
| --- | --- |
| `embed_server.py` | 向量服务，`POST /v1/embeddings`（OpenAI 形状，主线客户端原样可调）、`GET /healthz`（含自身 RSS）、`GET /v1/models`；只绑 127.0.0.1 |
| `fetch_model.py` + `models/MANIFEST.json` | 按提交号钉死的模型下载与 SHA-256 校验（只用标准库） |
| `requirements-embed.txt` | 向量服务依赖（onnxruntime、tokenizers、numpy），单独装进 `deploy/.venv` |
| `rebuild_index.py` | 用本机服务按主线同一切分器重建索引，写 `deploy/data/kbta.db`，拒绝写主线库 |
| `check_contract.py` | 用主线 `EmbeddingClient` 真调服务，核对接口契约（含令牌、错模型名、非法请求） |
| `smoke_deploy.py` | 真实 MCP 服务 + 部署索引 + 小模型 + 问答模型的端到端冒烟 |
| `eval_sample.py` | 五期评测集固定种子抽 20 题真跑，并与 bge-m3 那轮全量评测逐题对比 |
| `calibrate_threshold.py` | 按 bge-m3 定阈值的同一方法（应答探针 top-1 ＋ 跨文档块相似度分位点）为部署索引重标 `KBTA_QA_MIN_SCORE`，不读评测集 |
| `eval_full.py` | 部署配置下用五期评测运行器原样跑 80 题，跑两轮，按写定规则取略低一轮为正式口径，并与 bge-m3 逐题对照；结果在 `results/` |
| `selfcheck.py` | 按本文步骤从头走一遍（起服务 → 契约 → 重建 → 冒烟 → 可选抽测 → 关服务），记 RSS |

## 模型来源与哈希

BAAI 官方仓库只发布 PyTorch / safetensors 权重，没有 ONNX，所以：

- `model.onnx`：`Xenova/bge-small-zh-v1.5`@`75c43b06…`（`onnx/model.onnx`，fp32，94,851,877 字节），
  SHA-256 `69a0b846f4f116b5e6aabf9546ea6754d02264f3211a13a1bd69b31b8040749a`
- `tokenizer.json` / `config.json` / `pooling_config.json`（官方 `1_Pooling/config.json`）：`BAAI/bge-small-zh-v1.5`@`7999e1d3…`

完整地址与每个文件的哈希见 `models/MANIFEST.json`。`model.onnx` 不进 git（`.gitignore`），部署机上用 `fetch_model.py` 下载，
下载后大小与哈希都对上才落位；`embed_server.py` 用默认模型目录启动时每次都先校验一遍，对不上不起服务（用 `KBTA_EMBED_SERVER_MODEL_DIR` 指到清单外的目录时只打警告、不校验）。
2026-12-12 本机核对过：ONNX 里的 69 个权重张量与 BAAI 官方 `model.safetensors` 逐字节相同（官方 pooler 层不参与 CLS 池化，未导出）；
用官方权重写的独立 numpy 前向与 ONNX 输出对比，5 条文本的余弦相似度都是 1.0000000，最大绝对误差 1.2e-7。

## 部署机要求

- Linux x86_64，2 核 2G 够用；Python ≥ 3.11（实测 3.13）。
- 向量服务内存（实测，详见运行报告）：加载后 RSS 约 165–182 MB，推理时 172–200 MB，进程峰值 197–215 MB（出现在加载 ONNX 时）。
  默认配置是每次前向只送 1 条、关掉 onnxruntime 内存竞技场：实测这样最快也最省内存。
  改成 16 条一批并打开竞技场后 RSS 会涨到 432 MB 且不回落，2G 机器上别这么配。
- 主线问答 / MCP / 演示台进程另算（本单没测）。

## 部署步骤（Linux）

起服务的顺序：**向量服务 → （首次或文档有改动时）重建索引 → MCP 服务 / 演示台**。

下面假定仓库放在 `/opt/kb-ticket-agent`，服务用专门的系统用户 `kbta` 跑（不用 root）。

```bash
# 0. 系统用户与仓库归属
sudo useradd --system --home-dir /opt/kb-ticket-agent --shell /usr/sbin/nologin kbta
sudo chown -R kbta:kbta /opt/kb-ticket-agent
cd /opt/kb-ticket-agent
# 1. 主线环境与向量服务环境，两套分开
sudo -u kbta python3 -m venv .venv && sudo -u kbta .venv/bin/pip install -e .
sudo -u kbta python3 -m venv deploy/.venv && sudo -u kbta deploy/.venv/bin/pip install -r deploy/requirements-embed.txt
# 2. 下载并校验模型（约 95 MB；要走代理就设 HTTPS_PROXY）
sudo -u kbta python3 deploy/fetch_model.py
# 3. 环境文件：root 所有、kbta 组可读（750 / 640），不进仓库
sudo install -d -m 750 -o root -g kbta /etc/kbta
TOKEN=$(python3 -c 'import secrets;print(secrets.token_urlsafe(24))')
printf 'KBTA_EMBED_SERVER_TOKEN=%s\n' "$TOKEN" | sudo tee /etc/kbta/embed.env >/dev/null
sudo tee /etc/kbta/app.env >/dev/null <<EOF
KBTA_EMBED_BASE_URL=http://127.0.0.1:8090/v1
KBTA_EMBED_API_KEY=$TOKEN
KBTA_EMBED_MODEL=bge-small-zh-v1.5
KBTA_EMBED_TIMEOUT=60
KBTA_EMBED_BATCH_SIZE=16
KBTA_DB_PATH=deploy/data/kbta.db
KBTA_QA_MIN_SCORE=0.55
NO_PROXY=127.0.0.1,localhost
EOF
unset TOKEN
sudoedit /etc/kbta/app.env     # 手工补上 KBTA_LLM_BASE_URL / KBTA_LLM_API_KEY / KBTA_LLM_MODEL
sudo chown root:kbta /etc/kbta/*.env && sudo chmod 640 /etc/kbta/*.env
```

4. 起向量服务。下面的 systemd 单元可以照抄（本单只在 Windows 本机与 Colab Linux VM 上手动起过服务，这个单元文件本身没在真机上跑过）：

```ini
# /etc/systemd/system/kbta-embed.service
[Unit]
Description=kbta embedding server (bge-small-zh-v1.5 ONNX)
After=network.target

[Service]
User=kbta
Group=kbta
WorkingDirectory=/opt/kb-ticket-agent
EnvironmentFile=/etc/kbta/embed.env
Environment=KBTA_EMBED_SERVER_PORT=8090
Environment=KBTA_EMBED_SERVER_THREADS=2
ExecStart=/opt/kb-ticket-agent/deploy/.venv/bin/python deploy/embed_server.py
Restart=on-failure
RestartSec=5
# 退出码 2 是自检不过（模型文件坏、端口被占等），重启也好不了，别反复重载模型
RestartPreventExitStatus=2
MemoryMax=600M

[Install]
WantedBy=multi-user.target
```

`systemctl enable --now kbta-embed` 之后看 `journalctl -u kbta-embed`：先打出「模型文件 SHA-256 校验通过」「进程内探针自检通过」，
最后一行是 `READY http://127.0.0.1:8090/v1 …` 才算起好；自检不过进程会以退出码 2 退出，不会带病对外。
`curl -s http://127.0.0.1:8090/healthz` 能看到 `ok`、模型名、维度与当前 RSS。

5. 主线进程的环境变量（第 3 步已写进 `/etc/kbta/app.env`）。进程环境变量优先于仓库 `.env`，所以不用改 `.env`：

| 变量 | 部署值 | 说明 |
| --- | --- | --- |
| `KBTA_EMBED_BASE_URL` | `http://127.0.0.1:8090/v1` | 指本机服务，写到 `/v1`，客户端自己补 `/embeddings` |
| `KBTA_EMBED_API_KEY` | 与 `KBTA_EMBED_SERVER_TOKEN` 相同 | 服务没设令牌时也要填个非空占位值，客户端要求三项齐全 |
| `KBTA_EMBED_MODEL` | `bge-small-zh-v1.5` | 必须与索引里的模型名一致，否则检索返回 `INDEX_MODEL_MISMATCH`；服务对别的模型名回 404 |
| 向量维度 | 512 | 不是配置项：由模型决定，`/healthz` 的 `dim` 与索引 `kb_chunks.dim` 都应是 512 |
| `KBTA_DB_PATH` | `deploy/data/kbta.db` | 部署索引与运行库（工单、调用链也写这里） |
| `KBTA_EMBED_TIMEOUT` / `KBTA_EMBED_BATCH_SIZE` | `60` / `16` | 本机服务快，不用 Colab 那套 300 / 8 |
| `KBTA_LLM_*` | 问答模型凭据 | 与主线相同，只放环境文件 |
| `KBTA_QA_MIN_SCORE` | `0.55`（按小模型重标） | 2026-12-12 用为 bge-m3 定 0.55 的同一方法给 bge-small-zh-v1.5 重标：跨文档块两两相似度中位数 0.5478，取整为 0.55，低于 4 个应答探针的 top-1（0.6503–0.7745）。没用评测集调参。出处是 `deploy/calibrate_threshold.py` 和 `results/recal-bge-small-20261212/calibration.json`，该配置下 80 题两轮全量评测见同目录 `README.md`（正式口径答对 52/60，bge-m3 为 58/60） |
| `NO_PROXY` | 含 `127.0.0.1,localhost` | 机器上设了 `HTTP_PROXY` 时必须带，否则本机请求会绕代理 |

6. 核对契约、重建索引、冒烟（以 `kbta` 用户、主线虚拟环境跑，环境文件只读进这个子 shell）：

```bash
sudo -u kbta bash -c 'set -a; . /etc/kbta/embed.env; . /etc/kbta/app.env; set +a
  .venv/bin/python deploy/check_contract.py &&   # 全部 [PASS]
  .venv/bin/python deploy/rebuild_index.py &&    # 12 篇 → 132 块，与主线索引逐块一致（不一致就停），落库复核通过
  .venv/bin/python deploy/smoke_deploy.py'       # 真调问答模型约 2 次
```

7. 起 MCP 服务 / 演示台（`kbta-mcp`、`kbta-web`，带上第 5 步的环境变量）。生产只让一侧开后台巡检，另一侧设 `KBTA_SWEEP_INTERVAL_SECONDS=0`。

环境装好（第 0–2 步）之后，可以一条命令把「校验模型 → 起服务 → 契约 → 重建 → 冒烟（→ 可选 20 题抽测）→ 关服务」走一遍。服务由脚本临时起、令牌随机生成只放进子进程环境，跑完关掉；跑之前先停掉常驻的 `kbta-embed` 或换 `--port`：

```bash
.venv/bin/python deploy/selfcheck.py --embed-python deploy/.venv/bin/python [--with-eval --out-dir /tmp/kbta-selfcheck]
```

### 文档改了之后

改完 `corpus/` 再跑 `rebuild_index.py`。它要求切块数等于 `--expected-chunks`（默认 132），并要求切块结果与主线
`data/kbta.db` 逐块一致。文档确实改过时，带上新的块数和 `--allow-reference-diff` 重跑（如
`--expected-chunks 140 --allow-reference-diff`），并确认新块数的来由。默认全部重新向量化；加 `--incremental`
则只重算送嵌文本有变化的块。

## 回滚

- **回到主线 bge-m3**：去掉第 5 步那组环境变量（或停用环境文件）重启进程，即回到仓库 `.env` 的配置与 `data/kbta.db`。
  主线索引、评测集、默认配置本单都没动过。
- **重建出了问题**：`rebuild_index.py` 先取回全部向量，再在一个事务里写库；端点中途失败时库保持原样。
  想留退路就在重建前 `cp deploy/data/kbta.db deploy/data/kbta.db.bak`，坏了拷回来。
  注意这个库也存部署环境的工单，`rebuild_index.py` 只动 `kb_chunks` 表，不动工单。
- **向量服务起不来**：看日志里是哪一步自检不过。模型文件坏了就重跑 `fetch_model.py`（哈希不符的文件会被重新下载）；
  服务停掉期间问答返回 `EMBED_UNAVAILABLE`，不会拿别的向量凑答案。
- **整体撤掉**：停 `kbta-embed` 服务，删 `deploy/.venv`、`deploy/models/*/model.onnx`、`deploy/data/`，主线不受影响。
