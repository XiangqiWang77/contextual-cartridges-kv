"""Read the official Appendix C.1 prompt literals as data, without running upstream code."""

import ast
import hashlib
import json
import os
from pathlib import Path
from urllib.request import urlopen

REVISION = "ef34ba97a06049c34820506e2c283746284ae5f0"
SHA256 = "f5423ab4c6f1ef51a57f53484904f918801619bb493fdece33a74b4aa17fe1a8"
URL = f"https://raw.githubusercontent.com/HazyResearch/cartridges/{REVISION}/cartridges/data/resources.py"
FAMILIES = ("structuring", "summarization", "question", "use_case", "creative")
PROTOCOL = "scart-five-v1"
GENERIC = "scart-generic-v1"


def verify(data):
    if hashlib.sha256(data).hexdigest() != SHA256:
        raise ValueError("Unexpected Cartridges resource revision. Check CCKV_SEED_SOURCE.")
    return data


def resource():
    """One public dependency. Only a pinned URL is requested, never document contents."""
    if os.getenv("CCKV_SEED_SOURCE"):
        return verify(Path(os.environ["CCKV_SEED_SOURCE"]).read_bytes())
    cache = Path(os.environ.get("XDG_CACHE_HOME", Path.home() / ".cache")) / "cckv" / SHA256
    if cache.exists():
        return verify(cache.read_bytes())
    if os.getenv("CCKV_OFFLINE") == "1":
        raise FileNotFoundError("Preload the prompt resource or set CCKV_SEED_SOURCE")
    cache.parent.mkdir(parents=True, exist_ok=True)
    with urlopen(URL, timeout=30) as response:
        data = verify(response.read(100_000))
    tmp = cache.with_suffix(f".{os.getpid()}.tmp")
    tmp.write_bytes(data)
    tmp.replace(cache)
    return data


def _string(node, **substitutions):
    if isinstance(node, ast.Constant) and isinstance(node.value, str):
        return node.value
    if isinstance(node, ast.JoinedStr):
        return "".join(_string(part, **substitutions) for part in node.values)
    if isinstance(node, ast.FormattedValue) and isinstance(node.value, ast.Name):
        return substitutions[node.value.id]
    raise ValueError("Unsupported expression in pinned template")


def prompt_bank():
    """Expand 6 formats x 2 examples, 2 summaries, 3 questions and 2 singleton families."""
    funcs = {
        f.name: f.body for f in ast.parse(resource()).body if isinstance(f, ast.FunctionDef)
    }

    def body(key):
        return funcs[key + "_seed_prompt"]

    struct = body("structuring")
    formats = ast.literal_eval(struct[0].value)
    structured = []
    for fmt in formats:
        for node in struct[2].value.elts:
            example = _string(node, data_format=fmt)
            structured.append(_string(struct[-1].value, data_format=fmt, example=example))
    bank = {"structuring": structured}
    for family in ("summarization", "question", "creative"):
        bank[family] = ast.literal_eval(body(family)[0].value)
    bank["use_case"] = [_string(body("use_case")[0].value)]
    bank["generic"] = [_string(body("generic")[-1].value)]
    return bank


def draw(rng, bank, mode="five"):
    """Match sample_seed_prompts(..., batch_size=1) including its within-family RNG calls."""
    if mode not in ("five", "generic"):
        raise ValueError("Choose five or generic")
    family = rng.choices(FAMILIES if mode == "five" else ("generic",), k=1)[0]
    options = bank[family]
    if family == "structuring":
        index = 2 * rng.choice(range(6)) + rng.choice(range(2))
    elif family in ("generic", "use_case"):
        index = 0
    else:
        index = rng.choice(range(len(options)))
    return family, index, options[index]


if __name__ == "__main__":
    print(
        json.dumps(
            {
                "revision": REVISION,
                "sha256": SHA256,
                "variants": {k: len(v) for k, v in prompt_bank().items()},
            }
        )
    )
