# puli-cli

在 Apple silicon（MLX）上本地运行 [LoyalAI/Loyal-Puli-30B](https://huggingface.co/LoyalAI/Loyal-Puli-30B) 的轻量 CLI，以及开箱即用的 **OpenAI 兼容 HTTP API 服务**。

> 非官方项目。模型权重不在本仓库中；权重格式 `glimmer-ternary-v2` 与推理代码均为 [LoyalAI/Loyal-Puli-30B](https://huggingface.co/LoyalAI/Loyal-Puli-30B) 提供，本项目只是在其 `puli_mlx.py` 之上加了一层命令行与兼容 OpenAI 协议的本地服务。

## 功能

- **`puli ask` / `puli "问题"`**：一次问答，终端流式输出（思考过程可单独查看）
- **`puli serve`**：OpenAI 兼容 API（`/v1/chat/completions`、`/v1/models`、`/health`），支持流式 SSE、`reasoning_content` 思考字段、`stream_options.include_usage`
- **`puli download`**：从 Hugging Face 下载模型（可指定 `--mirror https://hf-mirror.com`）
- 可选 `--draft`：加载 Z Lab 的 DFlash 2 草稿模型加速
- 服务端只依赖 Python 标准库（不需要 FastAPI / uvicorn），推理依赖 `mlx-lm`

## 环境要求

| 项目 | 要求 |
|---|---|
| 机器 | Apple silicon Mac（arm64） |
| Python | 3.12 – 3.14（推荐 3.13） |
| 内存 | 模型峰值约 10 GB，建议 16 GB 及以上（32 GB 更宽松） |
| 磁盘 | 约 7 GB |
| 依赖 | `mlx-lm`、`transformers`（随 `mlx-lm` 安装） |

实测参考（Apple M6 / 32 GB / macOS 27.3，贪心解码）：模型加载约 20 秒，生成约 15 tokens/s，首 token（加载完成后）约 1.3 秒，峰值内存 9.5 GB。

## 安装

```bash
git clone https://github.com/jacksonon/puli-cli.git
cd puli-cli

uv venv --python 3.13 .venv
uv pip install --python .venv/bin/python -e .
```

（也可以 `pip install -e .` 到任意 Python 3.12+ 环境。）

## 下载模型（约 7 GB）

```bash
.venv/bin/puli download --local-dir ./puli
# 若 huggingface.co 无法直连：
.venv/bin/puli download --local-dir ./puli --mirror https://hf-mirror.com
```

等价于：

```bash
HF_ENDPOINT=https://hf-mirror.com hf download LoyalAI/Loyal-Puli-30B --local-dir puli
```

### 下载 DFlash 2 草稿模型（可选，约 5.5 GB）

```bash
# 只下载草稿模型（默认到 ./puli-dflash）
.venv/bin/puli download --draft-only --mirror https://hf-mirror.com

# 或者主模型 + 草稿模型一起下载
.venv/bin/puli download --local-dir ./puli --draft --mirror https://hf-mirror.com
```

下载后 `--draft` 会自动优先使用本地的 `./puli-dflash`（或 `--draft ./puli-dflash` 显式指定）；
没下载过时 `--draft` 会在首次启动时自动从 Hugging Face 拉取 `z-lab/Muse-Glimmer-30B-DFlash2`
（直连不通时加 `--mirror https://hf-mirror.com`，或先 `export HF_ENDPOINT=https://hf-mirror.com`）。

> 内存提醒：加载 DFlash 需要额外约 5.5 GB 内存（峰值 ~11.3 GB）。内存紧张的机器上开启后可能因换页而变慢；
> 它只加速 token 生成阶段，且对长提示反而更慢（模型卡实测：短回复 45→66 tok/s，6000-token 长提示 27→21 tok/s）。

## 命令行用法

```bash
# 直接提问（等价于 puli ask "..."）
.venv/bin/puli "用一句话回答：冰为什么会浮在水上？" --model-dir ./puli

# 显示思考过程、限制回复长度、调高思考强度
.venv/bin/puli ask "比较 HTTP/2 和 HTTP/3 的队头阻塞差异" \
  --model-dir ./puli --thinking --strength high --max-tokens 1024

# 输出 JSON（content / reasoning_content / usage）
.venv/bin/puli ask "写一个二分查找" --model-dir ./puli --json

# 从文件读取提示
.venv/bin/puli ask --file prompt.txt --model-dir ./puli

# 原始输出（包含思考与特殊 token）
.venv/bin/puli ask "hello" --model-dir ./puli --raw

# 可选：DFlash 2 草稿模型加速（短提示有效，长提示反而变慢）
.venv/bin/puli ask "hello" --model-dir ./puli --draft
```

常用参数：

| 参数 | 说明 |
|---|---|
| `--model-dir DIR` | 模型目录，需包含 `puli_mlx.py`、`*.st` 等文件（默认 `./puli`） |
| `--strength low\|medium\|high\|xhigh` | 思考强度，默认 `low` |
| `--max-tokens N` | 最大回复 token 数，默认 `2048` |
| `--temperature T` | 默认 `0`（贪心）；`1.0` 为模型自带采样设置，官方提示事实性更差 |
| `--thinking` | 把思考过程打印到 stderr |
| `--json` | 输出 JSON |
| `--raw` | 打印原始解码文本（含特殊 token） |
| `--file FILE` | 从文件读取提示词 |
| `--draft [REPO\|DIR]` | 启用 DFlash 2 草稿模型：优先用本地 `./puli-dflash`，否则用 `z-lab/Muse-Glimmer-30B-DFlash2`（另需约 5.5 GB 磁盘与内存） |
| `--mirror URL` | `--draft` 自动下载草稿模型时使用的 HF 镜像，如 `https://hf-mirror.com` |

## OpenAI 兼容服务

```bash
.venv/bin/puli serve --model-dir ./puli --host 127.0.0.1 --port 8000 --strength low
```

启动后：

```bash
# 模型列表
curl http://127.0.0.1:8000/v1/models

# 非流式
curl http://127.0.0.1:8000/v1/chat/completions \
  -H 'Content-Type: application/json' \
  -d '{
    "model": "puli",
    "messages": [{"role": "user", "content": "用一句话回答：冰为什么会浮在水上？"}],
    "max_tokens": 512,
    "reasoning_strength": "low"
  }'

# 流式（SSE）
curl -N http://127.0.0.1:8000/v1/chat/completions \
  -H 'Content-Type: application/json' \
  -d '{
    "model": "puli",
    "stream": true,
    "messages": [{"role": "user", "content": "hello"}]
  }'
```

Python（`openai` SDK 或任何 OpenAI 兼容客户端）：

```python
from openai import OpenAI

client = OpenAI(base_url="http://127.0.0.1:8000/v1", api_key="not-needed")
resp = client.chat.completions.create(
    model="puli",
    messages=[{"role": "user", "content": "hello"}],
    extra_body={"reasoning_strength": "low"},
)
print(resp.choices[0].message.content)
```

支持的请求字段：`messages`、`model`（仅作标识，固定为 `puli`）、`max_tokens` / `max_completion_tokens`、`temperature`（默认 `0`）、`stream`、`stream_options.include_usage`、`reasoning_strength`（或 `chat_template_kwargs.reasoning_strength`，取值 `low/medium/high/xhigh`）。思考内容通过响应中的 `reasoning_content` 字段返回（非流式为 message 字段，流式为 delta 字段）。

### 接入 OpenCode

见 [`examples/opencode.jsonc`](examples/opencode.jsonc)，把 `providers.puli` 合并进 `~/.config/opencode/opencode.json`。之后：

```bash
opencode models | grep puli        # 应看到 puli/puli
opencode run -m puli/puli "你好"
```

说明：本服务未实现工具调用解析，配置中 `capabilities.tools` 设为 `false`；`low/medium/high/xhigh` 四个 variant 通过请求体 `reasoning_strength` 切换思考强度。

## 说明与限制

- **单并发**：推理全局加锁，同一时间只处理一个请求（MLX 单机推理的常规做法）。
- **纯文本**：模型是 text-only，不支持图片/音频输入。
- **工具调用**：本版本只做普通对话；模型原生支持 ATEM 工具调用（通过 chat template），本项目暂未解析 `tool_calls`，传入 `tools` 不会生效。
- **思考通道**：按模型输出中的 ` to=user<|message|>` 标记切分「思考」与「最终回答」，与官方 `puli_mlx.py` 的解析方式一致；如遇截断或非标准输出，会尽量把剩余内容保留在 `reasoning_content` / 原始输出中。
- **模型许可**：权重遵循 Loyal AI 的 *No Anthropic License v1.0 (NAL)*，基座 Muse Glimmer 1.5 30B 为 Meta Apache-2.0。使用/分发权重前请阅读模型仓库的 `LICENSE-*.txt` 与 `USAGE_POLICY.md`。
- **本项目许可**：仅覆盖本仓库代码（MIT），不包含模型权重，也不是 Loyal AI 官方产品。

## 项目结构

```
puli-cli/
├── puli_cli/
│   ├── cli.py      # puli ask / serve / download 入口
│   ├── loader.py   # 加载模型目录里的 puli_mlx.py，封装 tokenizer/生成/思考切分
│   └── server.py   # 标准库实现的 OpenAI 兼容 SSE 服务
├── examples/
│   └── opencode.jsonc
├── pyproject.toml
└── README.md
```

## License

MIT © 2026 jacksonon. Model weights and the `glimmer-ternary-v2` inference scripts are © Loyal AI and distributed under their own licenses.
