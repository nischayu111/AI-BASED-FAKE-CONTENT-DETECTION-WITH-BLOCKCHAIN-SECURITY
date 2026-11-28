"""Compile contracts/ContentRegistry.sol with py-solc-x (downloads solc 0.8.19 on first use).

Pinned to solc 0.8.19 / EVM 'paris' so the bytecode avoids the PUSH0 opcode (solc >= 0.8.20 default),
which older Ganache/EVM versions reject.
"""
from __future__ import annotations
import json

from .config import ROOT, get_settings

SOLC_VERSION = "0.8.19"


def compile_contract() -> dict:
    try:
        import solcx
    except ImportError as e:
        raise RuntimeError(f"py-solc-x not installed: {e}")
    if SOLC_VERSION not in [str(v) for v in solcx.get_installed_solc_versions()]:
        solcx.install_solc(SOLC_VERSION)
    src = (ROOT / "contracts" / "ContentRegistry.sol").read_text()
    out = solcx.compile_source(src, output_values=["abi", "bin"], solc_version=SOLC_VERSION,
                               evm_version="paris", optimize=True, optimize_runs=200)
    _, iface = next(iter(out.items()))
    art = {"contract": "ContentRegistry", "solc": SOLC_VERSION, "abi": iface["abi"],
           "bytecode": "0x" + iface["bin"], "address": None}
    path = get_settings().contract_artifact
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(art, indent=1))
    return art
