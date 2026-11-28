"""REAL blockchain tests: need Ganache running + web3 + py-solc-x. Skipped otherwise (never faked)."""
import hashlib, json, os, tempfile, unittest, dataclasses

try:
    import web3  # noqa
    import solcx  # noqa
    HAVE = True
except ImportError:
    HAVE = False

from fakeguard.config import get_settings


def ganache_up():
    if not HAVE:
        return False
    from fakeguard.blockchain import BlockchainClient, BlockchainError
    try:
        BlockchainClient().w3()
        return bool(get_settings().chain_private_key)
    except BlockchainError:
        return False


@unittest.skipUnless(ganache_up(), "Ganache not reachable, CHAIN_PRIVATE_KEY unset or web3/solcx missing")
class RealChainTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        from fakeguard.blockchain import BlockchainClient
        from fakeguard.compile_contract import compile_contract
        cls.tmp = tempfile.TemporaryDirectory()
        s = dataclasses.replace(get_settings(), contract_artifact=__import__("pathlib").Path(cls.tmp.name) / "c.json")
        art = compile_contract()
        s.contract_artifact.write_text(json.dumps(art))
        cls.client = BlockchainClient(s)
        cls.deployed = cls.client.deploy()

    def test_register_and_verify(self):
        h = hashlib.sha256(os.urandom(16)).hexdigest()
        self.assertFalse(self.client.verify(h)["exists"])
        out = self.client.register(h, 77, "text")
        self.assertTrue(out["tx_hash"].startswith("0x"))
        v = self.client.verify(h)
        self.assertTrue(v["exists"])
        self.assertEqual((v["risk_score"], v["content_type"]), (77, "text"))
        w3 = self.client.w3()
        self.assertEqual(w3.eth.get_transaction_receipt(out["tx_hash"]).status, 1)

    def test_duplicate_rejected(self):
        from fakeguard.blockchain import BlockchainError
        h = hashlib.sha256(os.urandom(16)).hexdigest()
        self.client.register(h, 10, "image")
        with self.assertRaises(BlockchainError):
            self.client.register(h, 10, "image")


class ErrorHandlingTests(unittest.TestCase):
    """Works without a node: errors must be explicit, never silent success."""
    def test_unreachable_node(self):
        from fakeguard.blockchain import BlockchainClient, BlockchainError
        s = dataclasses.replace(get_settings(), web3_url="http://127.0.0.1:1")
        c = BlockchainClient(s)
        with self.assertRaises(BlockchainError):
            c.register("a" * 64, 5, "text")
        self.assertFalse(c.status()["connected"])


if __name__ == "__main__":
    unittest.main()
