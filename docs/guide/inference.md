# 推理、KV Cache 与交互接口

`src/sample.py` 从 checkpoint 读取训练配置、构造模型并加载参数，再读取匹配的分词器。命令行和网页复用这个加载与采样逻辑。基础模型默认读取 `ckpt_best.pt`，架构实验可显式指定 `ckpt_last.pt`。

## 次词元采样

每次前向得到最后位置的 `(B,1,V)` 打分。温度为零时直接取最大打分。其他温度先用于缩放 logits，随后依次应用 top-k、top-p、softmax 和随机抽样。top-k 保留最高分的一组候选，top-p 根据累计概率裁短候选集。每次把抽到的 token 加回序列，直到达到长度上限或命中 EOT 停止条件。

```bash
python src/sample.py --run runs/s100m --prompt "Once upon a time" \
  --max_new_tokens 64 --temperature 0.8 --top_k 50 --top_p 0.95 --seed 42
```

固定 checkpoint、prompt、采样参数、seed、设备、精度和缓存模式，方便比较重复运行。跨设备或 cache 模式时，接近的 logits 可能因浮点舍入改变采样路径。历史样例默认使用无缓存路径。

## KV Cache 如何复用计算

1. 首次前向读取提示词所在的完整窗口，为每层保存 K、V。每个缓存张量均为 `(B,H,past_len,D)`。
2. 生成下一步只传入上一步的新 token，让它的查询看见旧缓存和当前 token 的键值。缓存中已有 token 的投影仍可复用，新 token 的位置索引从 `past_len` 开始。
3. 达到 `block_size` 后，滑动窗口改变了位置和历史上下文，当前实现用最近的窗口重新做 prefill。窗口重建和缓存拼接的开销可能抵消部分加速。

用 CLI 的 `--no_cache` 或网页开关对照两条路径。若目标是测量吞吐，用 `src/bench_kv_cache.py` 按固定 token 数、精度和预热条件比较。见 [实验 D](../report/experiments.md#实验-dkv-cache-生成加速)。

## FastAPI 与 React

`app/common.py` 管理允许加载的 checkpoint、模型缓存、生成锁和实验图表。`app/server.py` 提供接口与静态前端，`app/web/src/lib/api.ts` 提供前端调用层。React 的创作视图发起单次生成，对比视图复用同一组参数观察不同模型或缓存设置。Gradio 入口 `app/app.py` 共用模型加载，用作备用演示。

| HTTP 接口 | 用途 |
| --- | --- |
| `GET /api/checkpoints` | 返回可选 checkpoint、默认项和示例 prompt |
| `GET /api/model?ckpt=...` | 返回指定 checkpoint 的模型信息 |
| `GET /api/compare-models?group=scale` | `scale` 比模型规模，`s10m` 或 `s100m` 比架构。缺权重时该项标记 `missing` |
| `POST /api/generate` | 校验 JSON 后，通过 SSE 逐段返回生成结果 |
| `GET /api/runs`、`GET /api/runs/{run}/curve` | 列出有训练曲线的实验并返回指定曲线 |
| `GET /api/figures`、`GET /api/results` | 列出对比图片和渲染结果表所需的 Markdown |

生成请求必须提供 `ckpt`。服务端默认 `prompt=""`、`max_new_tokens=200`、`temperature=0.8`、`top_k=50`、`top_p=1.0`、`seed=-1`、`use_cache=true`。prompt 最多 2,000 字符，生成长度 1–500，温度 0–2，top-k 0–500，top-p 大于 0 且不大于 1。top-k 为 0 或 top-p 为 1 时会关闭相应过滤，seed 为 −1 时选择随机种子。

```bash
curl -N http://127.0.0.1:7860/api/generate \
  -H 'Content-Type: application/json' \
  -d '{"ckpt":"runs/s10m/ckpt_best.pt","prompt":"Once upon a time","max_new_tokens":16,"seed":42}'
```

每条消息以 `data: <JSON>` 和一个空行分隔。正文事件含 `delta`，最后一条含 `done`、`seed`、`n_tokens`、`seconds`、`tok_s`。文本片段数量可能不同于生成 token 数。请求按生成锁串行执行，客户端断开时会关闭生成器释放锁。未列出的 checkpoint 返回 404。

[服务端源码](https://github.com/CSIntro04/tiny-llm/blob/main/app/server.py) · [前端维护说明](https://github.com/CSIntro04/tiny-llm/blob/main/app/web/README.md)
