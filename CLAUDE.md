# Agent & Code Style Conventions

North star: **simplicity** — fewer, smaller files and fewer functions; write less, not more. Match surrounding codebase conventions where they exist; otherwise follow these rules.

## Repository Layout

- **Do not edit `README.md`** (explicitly reserved for manual notes).
- `engine/`: Config-driven pipeline runner (`run.py`, `shore` CLI), backend orchestration (`backends.py`), export (`export.py`), `sglang-omni/`, and YAML configs (`engine/configs/`).
- `data_process/`: Stage processors (`vad/`, `uvr/`, `asr/`, `align/`, `rich_asr/`), unified backend/protocol/state/HTTP server, and `<shard>.tar` + `<shard>.jsonl` shard I/O (`data_reader.py`).
- `crawler/`: Site-specific crawlers, tar packaging (`pack.py`), and upload (`upload.py`).
- `docs/dataset-protocol.md`: v1.0 `<shard>.tar` + `<shard>.jsonl` data contract shared with downstream training repos (e.g., `sushi-roll`).
- `third-party/`: Git submodules (`demucs`, `sushi-roll`); exclude from searches and do not modify unless explicitly requested.
- `tests/`: Unit and protocol tests (`pytest`, `ruff check .`).

## Agent Behavior

### Explore & Search Efficiently
- **Search online first when stuck**: When hitting unfamiliar errors, library/framework quirks, or uncertain API behavior, search the web or official docs first instead of guessing or thrashing with trial-and-error edits.
- **Explore repo & tests first**: On entering a repo or subsystem, inspect its layout, configs, and existing tests—and run relevant tests—to learn conventions and baseline health before editing.
- **Avoid costly recursive searches**: Do not run broad recursive scans over repo roots, large trees, `.git`, `third-party/`, data/shard folders, checkpoints, or caches. Check top-level directory listings first and scope search tools (`rg`/`grep`/`find`) to targeted subdirectories and file globs.

### Experiment Rigor & Temporary Probes
- **Keep experiments strictly aligned**: Control variables across reproductions, benchmarks, and ablations—match baseline configs, hyperparameters, data splits, seeds, and eval metrics. Never introduce silent fallbacks, hidden defaults, or unlogged changes that invalidate comparisons.
- **Temporary tests, temporary means**: Use lightweight, disposable probes for ad-hoc checks (one-off commands, isolated minimal repros, or temporary scratch scripts) instead of modifying production code/configs or leaving behind temporary scaffolding and files.

### Execution Discipline & Verification
- **Read before editing; clarify ambiguity**: Read target code, configs, and callers before making edits—never fabricate APIs, field names, or paths. When requirements are ambiguous or affect pipeline stage protocols, YAML schemas, or the shard data contract, propose a brief plan and confirm first.
- **Surgical scope & root-cause fixes**: Edit only what the task requires; do not refactor unrelated files or reformat untouched code. Fix root causes rather than adding silent `try/except`, hidden fallbacks, or weakening/deleting test assertions.
- **Sync contracts & configs**: When changing config keys, CLI flags, or the `<shard>.tar` + `<shard>.jsonl` contract, update the corresponding YAMLs, `docs/dataset-protocol.md`, and tests together.
- **Honest verification & safety guardrails**: Run `ruff check .` and relevant `pytest` targets before finishing, and state clearly both what actually ran and what could not be verified (e.g., missing GPU, weights, or external services). Never run destructive or expensive actions (`git push`, `git reset --hard`, deleting shards/data, or launching large crawls/batch jobs) without explicit approval.

## Code Rules

### Simplicity & Non-Duplication
- Do not introduce a helper, wrapper, abstraction layer, base class, registry, or plugin system before a second concrete use/implementation exists right now AND genuinely clarifies the call site. Speculative generality is noise.
- Do not reinvent stdlib or already-imported dependencies (`itertools`, `functools`, `collections`, `pathlib`, `dataclasses`, `pydantic`, `torch.nn.functional`).
- Do not pre-extract single-call helpers for "cleaner main flow" unless reused or too long to read in one screen; a 60-line linear function beats three 20-line helpers called once each.
- Do not stack config dataclass + yaml loader + validator + CLI override when a lighter mechanism fits; match the repo's existing YAML config pattern.
- One concern per file != one function per file; related functions cohabit fine.

### Language & Comments
- English only in source code: comments, docstrings, log strings, CLI help. (User-facing translatable strings go through i18n; if a repo is non-English, match it.)
- Do not put module-top comments or docstrings at the start of files.
- Docstrings: Google-style, short (1–3 lines); keep class and function comments concise—do not write long blocks explaining every field; include Args/Returns only when non-obvious.
- Comments sparse, one-line, only for genuinely non-obvious constraints; restating code is noise. Put detailed "why" in design docs, commits, or PRs.
- No process markers (`★`, `# P1`, `# [FIX]`, `# TODO` without a ticket, `# === SECTION ===` banners, or manual log prefixes like `[Info]`/`[step N]`).
- No provenance leakage: never name other repos, upstream projects, or "the closed source" in source files.
- `# noqa: <code>` is allowed with a reason; bare `# noqa` is not.

### Naming
- Classes `PascalCase`; functions/variables `snake_case`; constants `UPPER_SNAKE`; `__double` only when name mangling is genuinely needed (rare).
- Do not name functions with a leading underscore (`_helper`); use clear plain names (`parse_record`).
- Names say what, not how (`load_checkpoint` not `do_thing`; `num_codebooks` not `n`). Single letters only for loop indices (`i`, `j`) or math (`x`, `y`, `t`).

### Typing & Data Structures
- Full modern type hints (`X | Y`, `list[...]`, `dict[str, object]`, `X | None`) with return types.
- One typing style per repo; do not mix `Optional[X]`/`Union[X, Y]` with `X | Y`. Use `requires-python >= 3.10` or `from __future__ import annotations`; use string quotes (`"ModelConfig"`) or `if TYPE_CHECKING:` for forward refs.
- Closed value sets use `Literal[...]` or `Enum`, not bare strings in comparisons.
- No `Any` / `any`; no bare `dict` / `list` / `tuple`.
- No mutable default arguments (`= []` / `= {}`). Use `None` sentinel or `field(default_factory=...)`.
- Internal value objects (config, messages, state) use `@dataclass(kw_only=True)` with `field(default_factory=...)` for mutable defaults.
- Cross-boundary schemas (API req/resp, untrusted input needing validation) use `pydantic.BaseModel`; do not hand-roll validators pydantic provides, and do not mix dataclass and pydantic for the same concept.

### Structure & Imports
- Split files exceeding ~400 lines; merge <30-line files that hold a single helper called once.
- Group imports: stdlib / third-party / local, blank-line separated, alphabetical within each group.
- No `__init__.py` re-exports (`from .x import *` forbidden); always import modules from package root (e.g., `from data_process.data_reader import AudioRecord`).
- No `sys.path.insert` hacks; use package imports or `PYTHONPATH` (or `pyrootutils.setup_root` in entry points only if the repo adopts it).
- No function-local imports except documented circular-dependency breaks; use `if TYPE_CHECKING:` with string quotes at the use site for type-only cycle breaks.
- One entry-point mechanism per repo. `if __name__ == "__main__"` and module-level side effects (env mutation, global state, resolver registration) belong only in entry-point scripts (`engine/run.py`, `crawler/`), never library modules.
- No dead code: unreachable branches, unused parameters, commented-out blocks, stale TODOs, or "kept for later" stubs.

### Error Handling & Maturity
- `assert` for internal invariants (shapes, device, dtype, controlled preconditions)—fail fast and loud consistently across sibling modules.
- `raise ValueError/RuntimeError/FileNotFoundError` for user input or environment errors.
- No bare `except:` and no silent `except Exception: pass`. Catch specific exceptions; if broad, log with a reason or re-raise.
- Maturity progression: temporary `try/except` during prototyping must be removed once mature. Defensive scaffolding (redundant `if x is not None and isinstance(...)`, dummy forwards, logger gymnastics, type-coercion loops, broad error-swallowing `try/except`) is debt, not safety. Every `try/except` and defensive `if` must answer "what breaks if I delete this?"—if nothing, delete it.
- Long-term workarounds get a one-line comment naming the constraint, not a multi-line essay.

### Logging
- One logging library per repo, configured once: stdlib `logging` (`logging.getLogger(__name__)`) with `%-style` formatting (`logger.info("Loading: %s", path)`).
- Terse English, no manual prefixes (`[Info]`, `[Warn]`, `[step N]`).
- `print` only for end-user CLI output (`--help`, visualization, `__main__` demo); runtime and debug info go through the logger.
- Distributed: guard rank-zero once via logger config or a `RankedLogger`-style adapter, not scattered `if is_main:` checks.

### Config & Magic Values
- No hardcoded URLs, absolute paths, hostnames, or unexplained magic numbers in source; use config files, env vars, or named constants at module top.
- Empirical constants get a name and one-line provenance comment (`DECODE_TOKS_PER_SEC = 6.7  # measured on H20`).
- One config mechanism per repo; do not ship "documentation-only" YAMLs that are never loaded.

### Training Scripts
- Split training code into `trainer.py` and `train.py`: encapsulate training logic in `trainer.py`, and keep `train.py` focused on config loading, wiring, and driving the loop.

### Tooling & Self-Review Checklist
- Run `ruff check .` and `pytest` before finishing; new logic gets a test.
- Review your own diff before claiming done:
  - Single-call helper -> inline; <30-line single-helper file -> merge; >400-line file -> split.
  - Interface/base class/registry with one implementation -> delete until a second exists.
  - Redundant `try/except` or `if isinstance / if x is not None` protecting no real failure mode -> delete.
  - Leading-underscore functions, file-top comments/docstrings, non-English code text, `★`/`# P1`/`# [FIX]` markers, banners, manual log prefixes -> remove.
  - Hardcoded paths/URLs, `sys.path.insert`, function-local imports, bare excepts, untyped signatures, `Any`/`Optional` mixing, mutable defaults, comments restating code -> fix.
  - Every comment: would a domain reader still need it? If no -> delete.

## Examples (Do / Don't)

### Comments — Don't
```python
# ★ Disable loralib auto-merge, switch to rsLoRA scaling = alpha/sqrt(r)
# merge_weights=False -> train()/eval() won't auto-merge; scaling=0 reliably emulates base model
# ==================== Reference Policy LoRA Snapshot (trust region, mirrors upstream) ====================
# ref = policy snapshot from N steps ago (not disable_lora=base): KL(policy||recent) trust region,
# does not cap improvements that need to move far from base...
```

### Comments — Do
```python
# Disable loralib auto-merge; use rsLoRA scaling = alpha/sqrt(r).
# ref = policy snapshot from N steps ago; KL(policy||recent) does not cap base-divergent gains.
```

### Simplicity & Naming — Don't
```python
def _load_json(path: Path) -> dict:        # called once, leading underscore
    with open(path, encoding="utf-8") as f:
        return json.load(f)
def _parse_config(raw: dict) -> Config:    # called once, leading underscore
    return Config(**raw)
def _validate(c: Config) -> None:          # called once, leading underscore
    assert c.lr > 0
def main():
    c = _validate(_parse_config(_load_json(cfg_path)))
```

### Simplicity & Naming — Do
```python
def main() -> None:
    with open(cfg_path, encoding="utf-8") as f:
        c = Config(**json.load(f))
    assert c.lr > 0
```

### Maturity — Don't
```python
def encode(tokens, model):
    try:
        out = model(tokens)
    except Exception as e:
        logger.warning("model failed: %s", e)   # silent zero on failure
        out = torch.zeros_like(tokens, dtype=torch.float32)
    if out is None:                             # model never returns None
        out = torch.zeros_like(tokens, dtype=torch.float32)
    if not isinstance(out, torch.Tensor):       # model returns Tensor
        out = torch.tensor(out)
    return out
```

### Maturity — Do
```python
def encode(tokens: torch.Tensor, model: nn.Module) -> torch.Tensor:
    return model(tokens)
```

### Logging — Don't
```python
logger.info(f"[Info] loading model: {path} (~43s)")
logger.warning("[Warn] judge unavailable! reward will be all 0, no training signal.")
```

### Logging — Do
```python
logger.info("Loading model: %s (~43s)", path)
logger.warning("Judge unavailable; reward will be 0, no training signal.")
```

### Typing — Don't
```python
def compute_log_probs(model, tokens, labels, mask, config=None):
def encode(self, tokenizer: any, ignore_loss_tokens: list[str] = []):
```

### Typing — Do
```python
def compute_log_probs(
    model: nn.Module,
    tokens: torch.Tensor,
    labels: torch.Tensor,
    mask: torch.Tensor,
    config: "ModelConfig | None" = None,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
    ...

def encode(
    self,
    tokenizer: PreTrainedTokenizerFast,
    ignore_loss_tokens: list[str] | None = None,
) -> EncodedMessage:
    if ignore_loss_tokens is None:
        ignore_loss_tokens = []
    ...
```

### Config — Don't
```python
url = config.get("url", "http://10.0.0.1:8990/evaluate")   # hardcoded URL
tmp_dir = "/mnt/shared/rollout_tmp"                        # hardcoded absolute path
est = max_tokens / 6.7                                     # unexplained magic number
```

### Config — Do
```python
url = config["judge_url"]                                  # from yaml/env, not a source default
tmp_dir = config["tmp_dir"]
DECODE_TOKS_PER_SEC = 6.7  # measured on H20; used to estimate rollout time
est = max_tokens / DECODE_TOKS_PER_SEC
```

### Imports — Don't
```python
_HERE = Path(__file__).resolve().parent
if str(_HERE) not in sys.path:
    sys.path.insert(0, str(_HERE))
from helper import do_thing           # script-style import
def main():
    import logging                    # function-local import
```

### Imports — Do
```python
import logging

from data_process.data_reader import AudioRecord
```
