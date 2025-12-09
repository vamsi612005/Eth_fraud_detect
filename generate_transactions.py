import random
from web3 import Web3

w3 = Web3(Web3.HTTPProvider("http://127.0.0.1:7545"))
accounts = w3.eth.accounts

for i in range(20):
    sender = random.choice(accounts)
    receiver = random.choice(accounts)

    # avoid sending to self
    while receiver == sender:
        receiver = random.choice(accounts)

    tx_hash = w3.eth.send_transaction({
        'from': sender,
        'to': receiver,
        'value': w3.to_wei(random.uniform(0.1, 1), 'ether')
    })

    print(f"Transaction {i+1}: {sender} -> {receiver}, Hash: {tx_hash.hex()}")

    w3.eth.wait_for_transaction_receipt(tx_hash)
