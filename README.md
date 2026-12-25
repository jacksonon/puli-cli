# puli-cli

在 Apple silicon（MLX）上本地运行 [LoyalAI/Loyal-Puli-1.5-30B](https://huggingface.co/LoyalAI/Loyal-Puli-1.5-30B) 的轻量 CLI，以及开箱即用的 **OpenAI 兼容 HTTP API 服务**。

> 非官方项目。模型权重不在本仓库中；权重格式 `glimmer-ternary-v1` 与推理代码均为 [LoyalAI/Loyal-Puli-1.5-30B](https://huggingface.co/LoyalAI/Loyal-Puli-1.5-30B) 提供，本项目只是在其 `puli_mlx.py` 之上加了一层命令行与兼容 OpenAI 协议的本地服务。
> 旧的 [LoyalAI/Loyal-Puli-30B](https://huggingface.co/LoyalAI/Loyal-Puli-30B)（`glimmer-ternary-v2`）也仍然支持，见文末「旧版 Puli 30B」。

## 功能

- **`puli ask` / `puli "问题"`**：一次问答，终端流式输出（思考过程可单独查看）
- **`puli serve`**：OpenAI 兼容 API（`/v1/chat/completions`、`/v1/models`、`/health`），支持流式 SSE、`reasoning_content` 思考字段、`stream_options.include_usage`
- **`puli download`**：从 Hugging Face 下载模型（可指定 `--mirror https://hf-mirror.com`）
- 服务端只依赖 Python 标准库（不需要 FastAPI / uvicorn），推理依赖 `mlx-lm`

## 环境要求

| 项目 | 要求 |
|---|---|
| 机器 | Apple silicon Mac（arm64） |
| Python | 3.12 – 3.14（推荐 3.13） |
| 内存 | 模型峰值约 9.6 GB，建议 16 GB 及以上（32 GB 更宽松） |
| 磁盘 | 约 7 GB（Puli 1.5 共 6.98 GB） |
| 依赖 | `mlx-lm>=0.32`、`transformers`（随 `mlx-lm` 安装） |

模型：**27.85B 参数 · 131K 上下文 · 三元权重 · 思考与工具调用（聊天模板）· 纯文本**。
`puli-cli` 默认把上下文上限截在 131072 tokens（模型 `config.json` 里写的 1M 位置数大于实际服务长度）。

实测参考（Apple M6 / 32 GB / 贪心解码）：模型加载约 25 秒，生成约 14–16 tokens/s，首个 token 约 2–3 秒（加载完成后，165 token 提示），峰值内存 9.6 GB。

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
HF_ENDPOINT=https://hf-mirror.com hf download LoyalAI/Loyal-Puli-1.5-30B --local-dir puli
```

模型目录里需要有 `puli_mlx.py`、`*.st`、`tokenizer.json`、`chat_template.jinja` 等文件；`--model-dir` 指向这个目录。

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
```

常用参数：

| 参数 | 说明 |
|---|---|
| `--model-dir DIR` | 模型目录，需包含 `puli_mlx.py`、`*.st` 等文件（默认 `./puli`） |
| `--strength low\|medium\|high\|xhigh` | 思考强度，默认 `low`（对应 Puli 1.5 模板的 `reasoning_effort`） |
| `--max-tokens N` | 最大回复 token 数，默认 `2048` |
| `--temperature T` | 默认 `0`（贪心）；`1.0` 为模型自带采样设置，官方提示事实性更差 |
| `--thinking` | 把思考过程打印到 stderr |
| `--json` | 输出 JSON |
| `--raw` | 打印原始解码文本（含特殊 token） |
| `--file FILE` | 从文件读取提示词 |
| `--mirror URL` | 设置 `HF_ENDPOINT`（如 `https://hf-mirror.com`） |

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
    "reasoning_effort": "low"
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
    extra_body={"reasoning_effort": "low"},
)
print(resp.choices[0].message.content)
```

支持的请求字段：`messages`、`model`（仅作标识，固定为 `puli`）、`max_tokens` / `max_completion_tokens`、`temperature`（默认 `0`）、`stream`、`stream_options.include_usage`、思考强度（`reasoning_effort` / `reasoning_strength` / `strength`，或放进 `chat_template_kwargs.reasoning_effort` / `chat_template_kwargs.reasoning_strength`，取值 `low/medium/high/xhigh`）。思考内容通过响应中的 `reasoning_content` 字段返回（非流式为 message 字段，流式为 delta 字段）。

### 接入 OpenCode

见 [`examples/opencode.jsonc`](examples/opencode.jsonc)，把 `providers.puli` 合并进 `~/.config/opencode/opencode.json`。之后：

```bash
opencode models | grep puli        # 应看到 puli/puli
opencode run -m puli/puli "你好"
```

说明：本服务未实现工具调用解析，配置中 `capabilities.tools` 设为 `false`；`low/medium/high/xhigh` 四个 variant 通过请求体切换思考强度。

## 说明与限制

- **单并发**：推理全局加锁，同一时间只处理一个请求（MLX 单机推理的常规做法）。
- **纯文本**：模型是 text-only，不支持图片/音频输入。
- **工具调用**：本版本只做普通对话；Puli 1.5 原生支持 ATEM 工具调用（通过 chat template），本项目暂未解析 `tool_calls`，传入 `tools` 不会生效。
- **思考通道**：按模型输出中的 ` to=user<|message|>` 标记切分「思考」与「最终回答」，与官方 `puli_mlx.py` 的解析方式一致；如遇到截断或非标准输出，会尽量把剩余内容保留在 `reasoning_content` / 原始输出中。
- **模型许可**：权重遵循 Loyal AI 的 *No Anthropic License v1.0 (NAL)*，基座 Muse Glimmer 1.5 30B 为 Meta Apache-2.0。使用/分发权重前请阅读模型仓库的 `LICENSE-*.txt` 与 `USAGE_POLICY.md`。该许可第 11 条限制 Anthropic 及其产品（含 Claude / Claude Code）使用。
- **本项目许可**：仅覆盖本仓库代码（MIT），不包含模型权重，也不是 Loyal AI 官方产品。

## 旧版 Puli 30B（glimmer-ternary-v2）

旧模型仍然可用，并且保留原本的 DFlash 2 草稿模型加速：

```bash
.venv/bin/puli download --legacy --local-dir ./puli-old            # LoyalAI/Loyal-Puli-30B
.venv/bin/puli download --legacy --draft --local-dir ./puli-old    # 同时下载 DFlash 2 草稿模型
.venv/bin/puli ask "hello" --model-dir ./puli-old --draft
```

仓库会自动识别模型版本（模板里的 `reasoning_effort` / `reasoning_strength` 以及 `puli_mlx.py` 的 token 输出形式）。
Puli 1.5 没有 `dflash_mlx.py`，官方未发布对应的 DFlash 草稿模型，因此对 1.5 使用 `--draft` 会直接报错提示。

## 项目结构

```
puli-cli/
├── puli_cli/
│   ├── cli.py      # puli ask / serve / download 入口
│   ├── loader.py   # 加载模型目录里的 puli_mlx.py，封装 tokenizer/生成/思考切分
│   └── server.py   # 标准库实现的 OpenAI 兼容 SSE 服务
├── examples/
│   └── opencode.jsonc
├── tests/
│   └── test_puli_cli.py
├── pyproject.toml
└── README.md
```

## License

MIT © 2026 jacksonon. Model weights and the `glimmer-ternary-v1` (and legacy `v2`) inference scripts are © Loyal AI and distributed under their own licenses.
