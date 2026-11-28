"""Web3.py client for the ContentRegistry contract on a Ganache chain.

Every method talks to the real node; nothing is simulated. If the node,
key or deployment is missing, a BlockchainError explains what to fix.
"""
from __future__ import annotations
import json

from .config import Settings, get_settings
from .hashing import is_valid_sha256


class BlockchainError(Exception):
    pass


def _hex(b) -> str:
    h = b.hex() if hasattr(b, "hex") else str(b)
    return "0x" + h.removeprefix("0x")


class BlockchainClient:
    def __init__(self, settings: Settings | None = None):
        self.s = settings or get_settings()
        self._w3 = None
        self._contract = None

    # ---- connection ----
    def w3(self):
        if self._w3 is None:
            try:
                from web3 import Web3
            except ImportError as e:
                raise BlockchainError(f"web3 not installed: {e}")
            w3 = Web3(Web3.HTTPProvider(self.s.web3_url, request_kwargs={"timeout": 15}))
            if not w3.is_connected():
                raise BlockchainError(f"Cannot reach node at {self.s.web3_url}. Run start_ganache.bat first.")
            self._w3 = w3
        return self._w3

    def _account(self):
        if not self.s.chain_private_key:
            raise BlockchainError("CHAIN_PRIVATE_KEY is not set in .env (copy one key printed by Ganache).")
        key = self.s.chain_private_key.strip()
        key = key if key.startswith("0x") else "0x" + key
        try:
            return self.w3().eth.account.from_key(key)
        except ValueError as e:
            raise BlockchainError(f"Invalid CHAIN_PRIVATE_KEY: {e}")

    def _artifact(self) -> dict:
        p = self.s.contract_artifact
        if not p.exists():
            raise BlockchainError("Contract not compiled/deployed. Run deploy_contract.bat.")
        return json.loads(p.read_text())

    def contract(self):
        if self._contract is None:
            art = self._artifact()
            if not art.get("address"):
                raise BlockchainError("Contract not deployed yet. Run deploy_contract.bat.")
            w3 = self.w3()
            addr = w3.to_checksum_address(art["address"])
            if not w3.eth.get_code(addr):
                raise BlockchainError("No contract code at the saved address (was Ganache restarted?). "
                                      "Run deploy_contract.bat again.")
            self._contract = w3.eth.contract(address=addr, abi=art["abi"])
        return self._contract

    def status(self) -> dict:
        try:
            w3 = self.w3()
            st = {"connected": True, "chain_id": w3.eth.chain_id, "block": w3.eth.block_number,
                  "contract": None, "account": None, "note": ""}
        except BlockchainError as e:
            return {"connected": False, "note": str(e)}
        try:
            st["account"] = self._account().address
        except BlockchainError as e:
            st["note"] = str(e)
        try:
            st["contract"] = self.contract().address
        except BlockchainError as e:
            st["note"] = (st["note"] + " " + str(e)).strip()
        return st

    # ---- transactions ----
    def _send(self, fn):
        w3, acct = self.w3(), self._account()
        tx = fn.build_transaction({"from": acct.address, "nonce": w3.eth.get_transaction_count(acct.address),
                                   "chainId": w3.eth.chain_id, "gasPrice": w3.eth.gas_price})
        signed = acct.sign_transaction(tx)
        raw = getattr(signed, "raw_transaction", None) or signed.rawTransaction  # web3 v7 / v6
        txh = w3.eth.send_raw_transaction(raw)
        rcpt = w3.eth.wait_for_transaction_receipt(txh, timeout=60)
        if rcpt.status != 1:
            raise BlockchainError(f"Transaction reverted: {_hex(txh)}")
        return txh, rcpt

    def deploy(self) -> dict:
        art = self._artifact()
        w3 = self.w3()
        c = w3.eth.contract(abi=art["abi"], bytecode=art["bytecode"])
        txh, rcpt = self._send(c.constructor())
        art["address"] = rcpt.contractAddress
        art["deploy_tx"] = _hex(txh)
        art["chain_id"] = w3.eth.chain_id
        self.s.contract_artifact.write_text(json.dumps(art, indent=1))
        self._contract = None
        return {"address": rcpt.contractAddress, "tx_hash": _hex(txh), "block": rcpt.blockNumber}

    def register(self, sha256_hex: str, risk_score: float, content_type: str) -> dict:
        if not is_valid_sha256(sha256_hex):
            raise BlockchainError("Invalid SHA-256 value")
        existing = self.verify(sha256_hex)
        if existing["exists"]:
            raise BlockchainError("This hash is already registered on-chain "
                                  f"(by {existing['submitter']} at {existing['timestamp_utc']}).")
        txh, rcpt = self._send(self.contract().functions.register(
            bytes.fromhex(sha256_hex), int(round(risk_score)), content_type))
        return {"tx_hash": _hex(txh), "block_number": rcpt.blockNumber, "gas_used": rcpt.gasUsed,
                "contract": self.contract().address}

    def verify(self, sha256_hex: str) -> dict:
        if not is_valid_sha256(sha256_hex):
            raise BlockchainError("Invalid SHA-256 value")
        exists, submitter, ts, risk, ctype = self.contract().functions.verify(bytes.fromhex(sha256_hex)).call()
        from datetime import datetime, timezone
        return {"exists": bool(exists), "submitter": submitter, "timestamp": int(ts),
                "timestamp_utc": datetime.fromtimestamp(ts, timezone.utc).strftime("%Y-%m-%d %H:%M:%S UTC")
                if exists else None, "risk_score": int(risk), "content_type": ctype}
