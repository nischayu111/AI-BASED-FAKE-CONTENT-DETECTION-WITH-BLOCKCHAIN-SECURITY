"""BlockchainClient Python logic against fake_web3 (NOT a real chain)."""
import dataclasses, json, sys, tempfile, unittest, types
from pathlib import Path

from fakeguard.config import get_settings
from . import fake_web3


class ClientLogicTests(unittest.TestCase):
    def setUp(self):
        self._saved = sys.modules.get("web3")
        sys.modules["web3"] = types.SimpleNamespace(Web3=fake_web3.Web3)
        fake_web3.Web3._chain = fake_web3._Chain()
        self.tmp = tempfile.TemporaryDirectory()
        art = Path(self.tmp.name) / "c.json"
        art.write_text(json.dumps({"abi": [], "bytecode": "0x00", "address": None}))
        self.s = dataclasses.replace(get_settings(), contract_artifact=art, chain_private_key="0x" + "1" * 64,
                                     web3_url="http://127.0.0.1:8545")
        from fakeguard.blockchain import BlockchainClient
        self.c = BlockchainClient(self.s)

    def tearDown(self):
        if self._saved is None:
            sys.modules.pop("web3", None)
        else:
            sys.modules["web3"] = self._saved
        self.tmp.cleanup()

    def test_not_deployed_error(self):
        from fakeguard.blockchain import BlockchainError
        with self.assertRaises(BlockchainError):
            self.c.register("a" * 64, 10, "text")

    def test_deploy_register_verify(self):
        d = self.c.deploy()
        self.assertEqual(d["address"], "0xDeployed")
        self.assertEqual(json.loads(self.s.contract_artifact.read_text())["address"], "0xDeployed")
        h = "c" * 64
        self.assertFalse(self.c.verify(h)["exists"])
        out = self.c.register(h, 63.6, "image")
        self.assertTrue(out["tx_hash"].startswith("0x") and len(out["tx_hash"]) == 66)
        v = self.c.verify(h)
        self.assertEqual((v["exists"], v["risk_score"], v["content_type"]), (True, 64, "image"))

    def test_duplicate_and_bad_hash(self):
        from fakeguard.blockchain import BlockchainError
        self.c.deploy()
        self.c.register("d" * 64, 5, "text")
        with self.assertRaises(BlockchainError):
            self.c.register("d" * 64, 5, "text")
        with self.assertRaises(BlockchainError):
            self.c.verify("nothex")

    def test_revert_raises(self):
        from fakeguard.blockchain import BlockchainError
        self.c.deploy()
        with self.assertRaises(BlockchainError):
            self.c.register("e" * 64, 101, "text")  # contract would revert

    def test_missing_or_bad_key(self):
        from fakeguard.blockchain import BlockchainClient, BlockchainError
        for key in (None, "0x123"):
            c = BlockchainClient(dataclasses.replace(self.s, chain_private_key=key))
            c.deploy.__self__  # noqa
            with self.assertRaises(BlockchainError):
                c.deploy()

    def test_status(self):
        self.c.deploy()
        st = self.c.status()
        self.assertTrue(st["connected"])
        self.assertEqual(st["contract"], "0xDeployed")
        bad = type(self.c)(dataclasses.replace(self.s, web3_url="http://unreachable"))
        self.assertFalse(bad.status()["connected"])


if __name__ == "__main__":
    unittest.main()
