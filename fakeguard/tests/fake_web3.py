"""In-memory stand-in for the `web3` package, used ONLY to unit-test BlockchainClient's Python logic
(signing flow, receipt handling, duplicate/revert errors). It is NOT a blockchain; real-chain tests
live in test_blockchain.py and need Ganache."""
import types


class _Fn:
    def __init__(self, chain, name, args):
        self.chain, self.name, self.args = chain, name, args

    def build_transaction(self, p):
        assert {"from", "nonce", "chainId", "gasPrice"} <= set(p), "tx params missing"
        return {"fn": self, **p}

    def call(self):
        h = self.args[0]
        assert isinstance(h, bytes) and len(h) == 32
        r = self.chain.records.get(h)
        return (True, *r) if r else (False, "0x" + "0" * 40, 0, 0, "")


class _Functions:
    def __init__(self, chain):
        self.chain = chain

    def register(self, h, risk, ctype):
        return _Fn(self.chain, "register", (h, risk, ctype))

    def verify(self, h):
        return _Fn(self.chain, "verify", (h,))


class _Contract:
    def __init__(self, chain, address=None):
        self.chain, self.address = chain, address
        self.functions = _Functions(chain)

    def constructor(self):
        return _Fn(self.chain, "deploy", ())


class _Eth:
    def __init__(self, chain):
        self.chain = chain
        self.chain_id, self.gas_price, self.block_number = 1337, 1, 1
        self.account = types.SimpleNamespace(from_key=self._from_key)

    def _from_key(self, key):
        if len(key) != 66:
            raise ValueError("bad key")
        return types.SimpleNamespace(address="0xAcc", sign_transaction=lambda tx: types.SimpleNamespace(raw_transaction=tx))

    def get_transaction_count(self, a): return 0
    def get_code(self, a): return b"\x01"
    def contract(self, address=None, abi=None, bytecode=None): return _Contract(self.chain, address)

    def send_raw_transaction(self, tx):
        fn = tx["fn"]
        self.chain.block += 1
        ok = True
        if fn.name == "register":
            h, risk, ctype = fn.args
            if h in self.chain.records or risk > 100:
                ok = False
            else:
                self.chain.records[h] = ("0xAcc", 1700000000, risk, ctype)
        self.chain.last = types.SimpleNamespace(
            status=1 if ok else 0, blockNumber=self.chain.block, gasUsed=50000,
            contractAddress="0xDeployed" if fn.name == "deploy" else None)
        return bytes.fromhex("ab" * 32)

    def wait_for_transaction_receipt(self, h, timeout=60): return self.chain.last


class _Chain:
    def __init__(self):
        self.records, self.block, self.last = {}, 1, None


class Web3:
    _chain = _Chain()

    class HTTPProvider:
        def __init__(self, url, request_kwargs=None):
            self.url = url

    def __init__(self, provider):
        self.provider = provider
        self.eth = _Eth(Web3._chain)

    def is_connected(self): return "unreachable" not in self.provider.url
    def to_checksum_address(self, a): return a
