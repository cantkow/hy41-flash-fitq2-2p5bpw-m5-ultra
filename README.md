# Hy4.1-flash (FITQ 2.0 2.5 bpw `fq2p5`, `dense4bpw`) on 1x Apple M5 Ultra (256 GB / 512 GB)

- **Live Telemetry Dossier (`20261230-015315-logic`):** [recipes.c21r.com](https://recipes.c21r.com/target/hy41-flash-fitq2-2p5bpw-dense4bpw-m5-ultra-256/20261230-015315-logic/) | [10-Question Logic Gate](https://recipes.c21r.com/logic/hy41-flash-fitq2-2p5bpw-dense4bpw-m5-ultra-256/)
- **Universal Weights (`86.76 GiB`):** [`BobClawblaw/Hy4.1-flash-FITQ2-2.5bpw-dense4bpw`](https://huggingface.co/BobClawblaw/Hy4.1-flash-FITQ2-2.5bpw-dense4bpw) @ `76dcb64604b2f0fcf7919ae0c0bf37593dfb931d`
- **Engine:** [`cantkow/TensorFold`](https://github.com/cantkow/TensorFold/tree/feat/hy41-quant-3bpw-dense6bpw) @ `6da6599eee` (Metal 4 NAX + 4-bit DFly2.1)
- **Official Lossless BF16 Baseline:** [1x M5 Ultra 512 GB](https://recipes.c21r.com/target/hy41-flash-bf16-m5-ultra-512/) | [PR #12519](https://github.com/ashhart/TensorFold/pull/12519) | [PR #12520](https://github.com/ashhart/TensorFold/pull/12520) | [PR #12521](https://github.com/ashhart/TensorFold/pull/12521) | [PR #12645](https://github.com/ashhart/TensorFold/pull/12645) | [PR #12646](https://github.com/ashhart/TensorFold/pull/12646) | [PR #12647](https://github.com/ashhart/TensorFold/pull/12647)
- **Sibling Recipes:** [1x / 2x DGX Spark (FITQ 2.0)](https://github.com/cantkow/hy41-flash-fitq2-2p5bpw-dgx-spark) | [1x M5 Ultra (EXL3 2.5 bpw)](https://github.com/cantkow/hy41-flash-exl3-2p5bpw-m5-ultra)

## Verified Qualification (`recipe-harness`, 256 GB M5 Ultra)

| Metric | FITQ 2.0 2.5 bpw `dense4bpw` (1x M5 Ultra 256 GB) | EXL3 2.5 bpw `dense4bpw` (1x M5 Ultra 256 GB) | Official Lossless BF16 (1x M5 Ultra 512 GB) |
|---|---|---|---|
| **Memory & Load** | `54.8 GiB` wired, `82.5 GiB` prompt cache, `27.9s` load, `131,072` ctx | `54.9 GiB` wired, `61.4 GiB` prompt cache, `49.9s` load, `131,072` ctx | `~246 GiB` wired, `131,072` ctx |
| **Speculative Decode (DFly2.1)** | **85.9 tok/s** (`1.58x` vs `54.3` plain; **109.7** code, `95.3` struct; `4/4` EXACT, `2.35` tok/rnd) | `77.3 tok/s` (`1.56x` vs `49.4` plain; `82.8` code, `96.2` struct; `4/4` EXACT) | `37.5 tok/s` (`2.68x` vs `14.0` plain, `4/4` EXACT) |
| **Cold Prefill (`4.7K / 18.6K / 37.2K`)** | `1,287.0 / 1,394.7 / 1,397.5 tok/s` | **1,605.1 / 1,744.4 / 1,750.7 tok/s** | `968.3 / 1,028.1 / 1,041.2 tok/s` |
| **Logic Gate (Off / On)** | **10/10** / **10/10** (`0` leaks) | **10/10** / **10/10** (`0` leaks) | `10/10` / `10/10` (`0` leaks) |
| **MMLU-57 / GSM8K-50 (Off)** | **51/57 (89.5%)** @ `68.1` / **50/50 (100.0%)** @ `99.9 tok/s` | `50/57 (87.7%)` @ `67.9` / `50/50 (100.0%)` @ `101.1 tok/s` | `50/57 (87.7%)` / `50/50 (100.0%)` |
| **Built-in Vision (`SigLIP2 ViT`)** | **6/6 (100.0%)** (`63.6 tok/s`, `5.2s`) | `6/6 (100.0%)` (`63.0 tok/s`, `5.9s`) | `6/6` (`33.1 tok/s`) |
| **Hermes Multi-Turn Agentic** | **PASS (`18.3s`)** (`4/4` modules, `0` repeats, `1,388.6 tok/s` T1, `88.5%` cache) | **PASS (`16.4s`)** (`1,614.0 tok/s` T1, `88.4%` cache) | PASS (`29.3s`, `88.5%` cache) |
| **Structured / Tools** | **18/18** (`12/12` parity) / **5/5** | **18/18** (`12/12` parity) / **5/5** | `18/18` (`12/12` parity) / `5/5` |

## Quick Start

```bash
# 1. Download pinned universal weights (86.76 GiB, 90 safetensors shards + signed fitq_manifest.json)
hf download BobClawblaw/Hy4.1-flash-FITQ2-2.5bpw-dense4bpw \
  --revision 76dcb64604b2f0fcf7919ae0c0bf37593dfb931d \
  --local-dir ~/models/Hy4.1-flash-FITQ2-2.5bpw-dense4bpw

# 2. Build TensorFold native (Metal 4 NAX, requires Zig 0.17.0)
git clone --branch feat/hy41-quant-3bpw-dense6bpw --single-branch https://github.com/cantkow/TensorFold.git ~/github/TensorFold
cd ~/github/TensorFold && git checkout 6da6599eee
zig build native -Doptimize=ReleaseFast

# 3. Serve on 0.0.0.0:8888 (131,072 context, 4-bit DFly2.1, SigLIP2 vision)
git clone https://github.com/cantkow/hy41-flash-fitq2-2p5bpw-m5-ultra.git
cd hy41-flash-fitq2-2p5bpw-m5-ultra
TENSORFOLD_API_KEY="apikey" ./serve_target.sh up 8888
```

## License

Recipe scripts and documentation are MIT licensed. Derived model weights follow the **Tencent Hy License, Version 1.0** from [`tencent/Hy4.1-flash`](https://huggingface.co/tencent/Hy4.1-flash).
