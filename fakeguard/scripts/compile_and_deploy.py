"""Compile ContentRegistry.sol and deploy it to the Ganache node in .env."""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from fakeguard.blockchain import BlockchainClient, BlockchainError
from fakeguard.compile_contract import compile_contract


def main():
    print("Compiling contract (first run downloads solc 0.8.19)...")
    compile_contract()
    print("Deploying to Ganache...")
    try:
        res = BlockchainClient().deploy()
    except BlockchainError as e:
        print(f"ERROR: {e}")
        return 1
    print(f"Deployed at {res['address']}\nTx {res['tx_hash']} (block {res['block']})")
    return 0


if __name__ == "__main__":
    sys.exit(main())
