# Private LLM for MLPilot

Runs an open-source LLM on your own server, so the AI features never send data to a cloud API.
See [the guide](../../docs/guide/performance.md#private-llm) for sizing, models and tuning.

| Hardware | Use | Model to start with |
|---|---|---|
| 1 GPU with 24 GB (L4, A10, RTX 4090) | `--profile gpu` (vLLM) | `Qwen/Qwen2.5-7B-Instruct-AWQ` (4-bit, handles Hindi) |
| 1 GPU with 48–80 GB (L40S, A100, H100) | `--profile gpu` | a 14B–32B instruct model, AWQ |
| CPU only | `--profile cpu` (Ollama) | `qwen2.5:3b`: works, but slowly; for trying the flow |

After it is up, on the Hub set `AC_LLM_URL`, `AC_LLM_MODEL` (`mlpilot-llm` for vLLM) and
`AC_LLM_REQUIRE_PRIVATE=1`. Then run the benchmark in Performance → Private LLM.
