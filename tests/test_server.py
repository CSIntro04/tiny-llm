"""网页界面后端（app/server.py）的测试：接口字段、流式生成与 generate_text 一致、路径校验。

运行：pytest tests/test_server.py（需要实际权重的测试在缺少模型时跳过）。
"""

import asyncio
import json
import sys
from pathlib import Path
from types import SimpleNamespace

import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "app"))
sys.path.insert(0, str(ROOT / "src"))

CKPT = "runs/s10m/ckpt_best.pt"
needs_weights = pytest.mark.skipif(not (ROOT / CKPT).exists(), reason=f"没有 {CKPT}")

from fastapi.testclient import TestClient  # noqa: E402

import common  # noqa: E402
import server  # noqa: E402
from common import get_model  # noqa: E402
from sample import generate_text  # noqa: E402
from server import app  # noqa: E402

client = TestClient(app)


def _events(resp) -> list[dict]:
    """把 SSE 响应拆成一条条 JSON。"""
    return [json.loads(line[len("data: "):]) for line in resp.text.splitlines() if line.startswith("data: ")]


@needs_weights
def test_checkpoints_and_model() -> None:
    r = client.get("/api/checkpoints").json()
    assert CKPT in r["items"] and len(r["examples"]) == 6
    m = client.get("/api/model", params={"ckpt": CKPT}).json()
    assert m["n_layer"] == 6 and m["vocab_size"] == 8192 and m["params"] > m["params_non_emb"]


@needs_weights
def test_only_main_runs_listed() -> None:
    # demo 页只展示正式训练的模型，不出现 debug / smoke / overfit 这些调试 run
    bad = ("debug", "smoke", "overfit")
    items = client.get("/api/checkpoints").json()["items"]
    assert items and not any(b in c for c in items for b in bad)
    runs = client.get("/api/runs").json()
    assert runs and not any(b in r for r in runs for b in bad)


@needs_weights
@pytest.mark.parametrize("temperature,top_k,top_p", [(0.8, 50, 1.0), (0.0, 0, 1.0), (1.2, 0, 0.9)])
def test_stream_matches_generate_text(temperature: float, top_k: int, top_p: float) -> None:
    """同一个 seed：流式拼起来的文本 == generate_text 一次性生成的文本。"""
    body = {"ckpt": CKPT, "prompt": "Once upon a time", "max_new_tokens": 60,
            "temperature": temperature, "top_k": top_k, "top_p": top_p, "seed": 123}
    ev = _events(client.post("/api/generate", json=body))
    assert ev[-1]["done"] and ev[-1]["seed"] == 123
    streamed = "".join(e["delta"] for e in ev[:-1])
    model, tok, _ = get_model(CKPT)
    expected = generate_text(model, tok, "Once upon a time", max_new_tokens=60, temperature=temperature,
                             top_k=top_k or None, top_p=top_p if top_p < 1 else None, seed=123)[0]
    assert streamed == expected


@pytest.mark.parametrize("override,expected", [({}, True), ({"use_cache": False}, False)])
def test_stream_passes_cache_option_and_actual_count(monkeypatch, override: dict, expected: bool) -> None:
    def stream(*args, use_cache, on_token_count):
        assert use_cache is expected
        yield "拼成一段"
        on_token_count(5)

    monkeypatch.setattr(server, "list_checkpoints", lambda: [CKPT])
    monkeypatch.setattr(server, "get_model", lambda _: (None, None, None))
    monkeypatch.setattr(server, "generate_stream", stream)
    ev = _events(client.post("/api/generate", json={"ckpt": CKPT, "seed": 123, **override}))
    assert ev[0] == {"delta": "拼成一段"}
    done = ev[-1]
    assert done["done"] and done["seed"] == 123 and done["n_tokens"] == 5
    assert done["tok_s"] > 0


def test_disconnect_releases_generation_lock(monkeypatch) -> None:
    def stream(*args, **kwargs):
        yield "第一个 token"
        pytest.fail("断开后仍继续生成")

    async def disconnect() -> None:
        first_delta = asyncio.Event()

        async def receive():
            await first_delta.wait()
            return {"type": "http.disconnect"}

        async def send(message):
            if message["type"] == "http.response.body":
                assert server.GPU_LOCK.locked()
                first_delta.set()
                await asyncio.sleep(1)

        response = server.GenerateResponse(server._stream(server.GenerateRequest(ckpt=CKPT)))
        await response({"type": "http", "asgi": {"spec_version": "2.3"}}, receive, send)
        assert first_delta.is_set()

    monkeypatch.setattr(server, "get_model", lambda _: (None, None, None))
    monkeypatch.setattr(server, "generate_stream", stream)
    asyncio.run(disconnect())
    assert not server.GPU_LOCK.locked()


@pytest.mark.parametrize("group", ["s10m", "s100m"])
def test_architecture_pair_and_checkpoint_allowlist(monkeypatch, tmp_path, group: str) -> None:
    gpt, llama = common.ARCHITECTURE_RUNS[group]
    gpt_path, llama_path = [f"runs/{run}/ckpt_last.pt" for run in (gpt, llama)]
    directory = tmp_path / "runs" / llama
    directory.mkdir(parents=True)
    (tmp_path / llama_path).touch()
    (directory / "ckpt_best.pt").touch()
    monkeypatch.setattr(common, "ROOT", tmp_path)
    monkeypatch.setattr(server, "list_checkpoints", lambda: common.list_checkpoints(tmp_path / "runs"))
    monkeypatch.setattr(server, "get_model", lambda _: (SimpleNamespace(num_params=lambda _: 100), None, {}))

    assert client.get("/api/checkpoints").json()["items"] == [llama_path]
    pair = client.get("/api/compare-models", params={"group": group}).json()
    assert [item["ckpt"] for item in pair] == [gpt_path, llama_path]
    assert [item["missing"] for item in pair] == [True, False]
    assert client.post("/api/generate", json={"ckpt": f"runs/{llama}/ckpt_best.pt"}).status_code == 404
    assert client.get("/api/compare-models", params={"group": "invalid"}).status_code == 422
    assert [item["run"] for item in client.get("/api/compare-models").json()] == common.COMPARE_RUNS


def test_rejects_unknown_paths() -> None:
    assert client.get("/api/model", params={"ckpt": "../etc/passwd"}).status_code == 404
    assert client.get("/api/model", params={"ckpt": "runs/smoke_s10m/ckpt_best.pt"}).status_code == 404
    assert client.get("/api/runs/smoke_s10m/curve").status_code == 404
    assert client.post("/api/generate", json={"ckpt": "runs/s10m/../../x.pt"}).status_code == 404
    assert client.get("/api/runs/nope/curve").status_code == 404
    assert client.post("/api/generate", json={"ckpt": CKPT, "temperature": 5}).status_code == 422


def test_training_endpoints() -> None:
    runs = client.get("/api/runs").json()
    assert "s10m" in runs
    assert client.get("/api/runs/s10m/curve").headers["content-type"] == "image/png"
    figs = client.get("/api/figures").json()
    assert figs and not any(f.startswith("app_") for f in figs)
    assert client.get(f"/figures/{figs[0]}").status_code == 200
