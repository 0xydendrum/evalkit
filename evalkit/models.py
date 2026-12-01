"""The benchmark models (user's pick, 2026-11-19: #1, #3, #4, #5, #6 of the >15 tokens/sec list) and how to serve them.

Display/colour order = this list's order. Every model is served the same way: llama-server, 4 slots x 4096 tokens,
thinking off (--reasoning off), temperature set by each task (0). MoE models copy their weights into RAM
(--load-mode none), which measured ~3x faster than memory-mapping on this PC.
"""
from dataclasses import dataclass, field
from pathlib import Path

from . import config

GGUF = Path(config.get("gguf_dir"))
HUB = Path(config.get("hf_hub"))
SLOTS, CTX_PER_SLOT = 4, 4096
DEFAULT_POOL = config.get("default_pool")   # shared KV pool when many slots run with no pool given (server_args)


@dataclass
class Model:
    key: str
    label: str
    file: Path
    extra: list = field(default_factory=list)
    ram_gb: int = 4            # memguard budget (system RAM the job may take)
    measured_tps: float = 0.0  # single-chat speed measured earlier (for time estimates)
    moe: bool = False          # mixture-of-experts: picks the "moe" count of --parallel
    server: str = "llama_server"   # config key of the llama-server build that can load it
    env: dict = field(default_factory=dict)   # extra environment for its llama-server

    @property
    def available(self):
        return self.file.exists()


INKLING = Path.home() / "Downloads"      # folder holding the Inkling GGUF: edit for your machine
# Its template has no thinking switch (--reasoning off is ignored; --reasoning-budget 0 loops on its message tokens).
# Even at effort 0 it spent the whole 256-token multiple-choice reply thinking and every MC item scored wrong (run
# 20261125-2123-1). data/inkling-nothink.jinja = its own template + an empty, closed thinking block before the reply,
# the same "thinking off" every other model gets.
# 2.4.0: served like octoling's final profile (drydock/driver/serve-inkling-tuned.sh PROFILE=final, 2026-11-30): P40
# only with --fit off, KV f16 (q8_0 dequant is slow on Pascal), GGML_CUDA_GRAPHS_PASCAL=1; 1.88x end to end vs stock.
INKLING_ARGS = ["--device", "CUDA1", "--fit", "off", "-ngl", "99", "-fa", "on", "-ub", "256",
                "--chat-template-kwargs", '{"reasoning_effort": 0}',
                "--chat-template-file", str(Path(__file__).resolve().parent / "data" / "inkling-nothink.jinja")]
INKLING_ENV = {"GGML_CUDA_GRAPHS_PASCAL": "1"}
DISTILL = Path.home() / "Dump" / "Models" / "distill-candidates"

MODELS = [
    Model("gemma-e2b", "Gemma 4 E2B Q3_K_M", GGUF / "gemma-4-E2B-it-Q3_K_M.gguf", ram_gb=4, measured_tps=73.9),
    Model("qwen35-9b", "Qwen3.5 9B UD-Q4_K_XL",
          HUB / "models--unsloth--Qwen3.5-9B-GGUF/snapshots/3885219b6810b007914f3a7950a8d1b469d598a5/Qwen3.5-9B-UD-Q4_K_XL.gguf",
          ram_gb=4, measured_tps=51.0),
    Model("gemma-12b", "Gemma 4 12B Q4_K_M", GGUF / "gemma-4-12b-it-Q4_K_M.gguf", ram_gb=4, measured_tps=39.9),
    Model("gemma-26b-a4b", "Gemma 4 26B-A4B UD-Q4_K_M (MoE)", GGUF / "gemma-4-26B-A4B-it-UD-Q4_K_M.gguf",
          ["--load-mode", "none"], ram_gb=12, measured_tps=37.5, moe=True),
    Model("qwen35-35b-a3b", "Qwen3.5 35B-A3B UD-IQ4_XS (MoE)", GGUF / "Qwen3.5-35B-A3B-UD-IQ4_XS.gguf",
          ["--load-mode", "none"], ram_gb=12, measured_tps=47.2, moe=True),
    # added 2026-11-19 (user request): dense 27B, 16.6 GB file, so ~6 GB spills into system RAM; speed measured on
    # the first run (estimate until then)
    # Linux 2026-11-22: UD-Q4_K_XL (17 GB) fits in the 3060 + P40 (36 GB VRAM); speed is an estimate until measured
    Model("qwen38-27b", "Qwen3.8 27B UD-Q4_K_XL (dense)", GGUF / "Qwen3.8-27B" / "Qwen3.8-27B-UD-Q4_K_XL.gguf",
          ["--load-mode", "none"], ram_gb=10, measured_tps=20.0),
    # custom quant (flashnext-tests, 2026-11-22): experts IQ3_XXS gate/up + IQ4_NL down, IQ4_NL n-gram table, ~88 GB;
    # 125B MoE / 6B active, spills to RAM + NVMe. Server settings = serve-flashnext.sh (-ub 1024 best for pp).
    Model("flashnext-iq4t", "Qwen3.8 Flash Next custom iq4t (MoE)",
          Path("/mnt/models/Qwen3.8-Flash-Next/Qwen3.8-Flash-Next-fn-iq3mix-iq4table.gguf"),
          ["-fitt", "1024", "-ub", "1024", "-b", "2048", "-fa", "on"], ram_gb=22, measured_tps=14.45, moe=True),
    # added 2026-11-25 (user request): Inkling-2-Mini (128x1.8B MoE, arch inkling2_loop: llama.cpp master only) and its
    # uncensored copy, served like drydock/driver/serve-inkling.sh: the P40 must be device 0 (this arch's compute buffer
    # lands there and OOMs the 3060), -ub 256. Fully on the GPUs (~23 GB P40 + ~4 GB 3060). ~16 tok/s on the P40.
    Model("inkling2-mini", "Inkling 2 Mini UD-Q4_K_M (MoE)", INKLING / "Inkling-2-Mini-UD-Q4_K_M.gguf",
          INKLING_ARGS, ram_gb=4, measured_tps=23.2, moe=True, server="llama_server_master", env=INKLING_ENV),
    Model("inkling2-mini-unc", "Inkling 2 Mini Uncensored AD-Q4_K (MoE)", INKLING / "Inkling-2-Mini-Uncensored-AD-Q4_K.gguf",
          INKLING_ARGS, ram_gb=4, measured_tps=23.2, moe=True, server="llama_server_master", env=INKLING_ENV),
    # added 2026-11-30 (2.4.0): the models left after the cleanup; speeds are estimates until the first run measures them
    Model("qwen35-4b", "Qwen3.5 4B UD-Q4_K_XL", DISTILL / "Qwen3.5-4B-UD-Q4_K_XL.gguf", ram_gb=4, measured_tps=60.0,
          server="llama_server_master"),
    # looped arch (2 loops): needs the brianchmielNV fork; ~16x slower than Qwen3.5-4B as a card writer (llm-speedups)
    Model("dory-4b", "Nemotron Dory 1.0 4B Q5_K_M (looped)", DISTILL / "NVIDIA-Nemotron-Labs-Dory1.0-4B-Q5_K_M.gguf",
          ram_gb=4, measured_tps=20.0, server="llama_server_dory"),
]
# ram_gb is memguard's admission budget, not a hard cap. 2026-11-19: 14 for the 35B-A3B starved with Docker running
# (14 + 6 reserve > 19.8 GiB free); ~8 GB of its 17.5 GB sits in RAM, so 12 like the 26B-A4B.
BY_KEY = {m.key: m for m in MODELS}


def on_disk():
    """Models whose GGUF is currently on disk."""
    return [m for m in MODELS if m.available]


def server_args(m, port, slots=None, pool=None, kv=None):
    """slots > SLOTS is the "many requests at once" accelerant (spill-speedup-research F4): one server, many slots
    sharing ONE KV pool (--kv-unified) of `pool` tokens, each request still capped at CTX_PER_SLOT. 2026-11-19: a
    private 4096-token cache per slot (32 x 4096 = 131k) pushed layers to the CPU and made the 9B ~3x slower; F4 ran
    32 slots in a 10-16k pool. kv: cache type for K and V (F4's best numbers used q8_0); None keeps f16."""
    slots = slots or SLOTS
    if slots > SLOTS:
        # default pool 32k, never slots x 4096: the parallel probe (2026-11-19) found 16-32k best or tied on every
        # model, and 131k is the size that pushed layers to the CPU in round 2
        ctx = ["-np", str(slots), "--kv-unified", "--kv-unified-per-slot", str(CTX_PER_SLOT),
               "-c", str(pool or min(slots * CTX_PER_SLOT, DEFAULT_POOL))]
    else:
        ctx = ["-np", str(slots), "-c", str(slots * CTX_PER_SLOT)]
    kv_args = ["-ctk", kv, "-ctv", kv] if kv and kv != "f16" else []
    fit = [] if "--fit" in m.extra else ["--fit", "on"]
    dev = config.get("devices")    # e.g. CUDA1 keeps every model on the P40 while a delegate holds the 3060
    dev = ["--device", dev] if dev and "--device" not in m.extra else []
    return (["-m", str(m.file), "--port", str(port), "--host", "127.0.0.1", "--alias", "local"] + ctx + kv_args + fit +
            dev + ["--reasoning", "off", "--no-webui", "--cache-ram", "0"] + m.extra)
