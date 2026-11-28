@echo off
echo Copy ONE private key printed below into CHAIN_PRIVATE_KEY in .env (test chain only).
ganache --server.host 127.0.0.1 --server.port 8545 --chain.chainId 1337
