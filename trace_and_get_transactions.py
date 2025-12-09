import random
from web3 import Web3
import pandas as pd

w3 = Web3(Web3.HTTPProvider("http://127.0.0.1:7545"))

def get_wallet_transactions(wallet):
    wallet_txs = []

    latest_block = w3.eth.block_number

    for block_num in range(latest_block + 1):
        block = w3.eth.get_block(block_num, full_transactions=True)

        for tx in block.transactions:
            if tx["from"] == wallet or tx["to"] == wallet:
                wallet_txs.append(tx)

    return wallet_txs

# def trace_chain(wallet):
#     print(f"\n🔍 Starting trace for wallet: {wallet}\n")

#     txs = get_wallet_transactions(wallet)

#     # Filter only incoming transactions
#     incoming = [tx for tx in txs if tx["to"].lower() == wallet.lower()]

#     if not incoming:
#         print("❌ No incoming transactions found for this wallet.")
#         return []

#     # Start with earliest incoming transaction
#     incoming_sorted = sorted(incoming, key=lambda x: x.blockNumber)
#     first_tx = incoming_sorted[0]

#     print(f"🟦 First incoming transaction:")
#     print(f"   Block {first_tx.blockNumber} | {first_tx['from']} → {first_tx['to']}\n")

#     trace = [first_tx]
#     current_wallet = first_tx["from"]
#     step = 1

#     while True:
#         print(f"➡️ Step {step}: Looking for incoming tx to: {current_wallet}")

#         prev_txs = get_wallet_transactions(current_wallet)
#         prev_incoming = [tx for tx in prev_txs if tx["to"].lower() == current_wallet.lower()]

#         if not prev_incoming:
#             print(f"❌ No earlier incoming transactions for {current_wallet}. Trace complete.\n")
#             break

#         # earliest incoming to this wallet
#         prev_incoming_sorted = sorted(prev_incoming, key=lambda x: x.blockNumber)
#         prev_first = prev_incoming_sorted[0]

#         print(f"✔ Found previous:")
#         print(f"   Block {prev_first.blockNumber} | {prev_first['from']} → {prev_first['to']}")

#         trace.append(prev_first)
#         current_wallet = prev_first["from"]
#         step += 1

#     print("🥳 Trace Finished!\n")
#     return trace

def trace_full_chain(wallet, file_name="trace_output.xlsx"):
    print(f"\n🔍 Starting full-chain trace for wallet: {wallet}\n")

    # -------------------------------------------------------------------
    # 1️⃣  TO CHAIN (trace backwards)
    # -------------------------------------------------------------------

    print("\n====================")
    print("📘 STARTING TO CHAIN")
    print("====================\n")

    to_chain = []
    current_wallet = wallet
    step = 1

    while True:
        print(f"➡️ Step {step}: Looking for incoming tx to: {current_wallet}")

        txs = get_wallet_transactions(current_wallet)
        incoming = [tx for tx in txs if tx["to"].lower() == current_wallet.lower()]

        if not incoming:
            print(f"❌ No more incoming transactions for {current_wallet}.")
            break

        incoming_sorted = sorted(incoming, key=lambda x: x.blockNumber)
        first_tx = incoming_sorted[0]

        print(f"✔ Found incoming tx: Block {first_tx.blockNumber} | {first_tx['from']} → {first_tx['to']}\n")

        to_chain.append({
            "block": first_tx.blockNumber,
            "from": first_tx["from"],
            "to": first_tx["to"]
        })

        current_wallet = first_tx["from"]
        step += 1

    print("📘 TO-CHAIN TRACE COMPLETE\n")

    # -------------------------------------------------------------------
    # 2️⃣  EXPORT TO CHAIN TO EXCEL (Sheet 1)
    # -------------------------------------------------------------------

    df_to = pd.DataFrame(to_chain)

    with pd.ExcelWriter("trace_output_to.xlsx", engine='openpyxl') as writer:
        df_to.to_excel(writer, sheet_name="TO_CHAIN", index=False)

    print(f"📁 TO chain exported to Excel: trace_output_to.xlsx\n")

    # -------------------------------------------------------------------
    # 3️⃣  FROM CHAIN (trace forwards)
    # -------------------------------------------------------------------

    print("\n======================")
    print("📗 STARTING FROM CHAIN")
    print("======================\n")

    from_chain = []
    current_wallet = wallet
    step = 1

    while True:
        print(f"➡️ Step {step}: Looking for outgoing tx from: {current_wallet}")

        txs = get_wallet_transactions(current_wallet)
        outgoing = [tx for tx in txs if tx["from"].lower() == current_wallet.lower()]

        if not outgoing:
            print(f"❌ No more outgoing transactions from {current_wallet}.")
            break

        outgoing_sorted = sorted(outgoing, key=lambda x: x.blockNumber)
        next_tx = outgoing_sorted[0]

        print(f"✔ Found outgoing tx: Block {next_tx.blockNumber} | {next_tx['from']} → {next_tx['to']}\n")

        from_chain.append({
            "block": next_tx.blockNumber,
            "from": next_tx["from"],
            "to": next_tx["to"]
        })

        current_wallet = next_tx["to"]
        step += 1

    print("📗 FROM-CHAIN TRACE COMPLETE\n")

    # -------------------------------------------------------------------
    # 4️⃣  EXPORT FROM CHAIN TO EXCEL (Sheet 2)
    # -------------------------------------------------------------------

    df_from = pd.DataFrame(from_chain)

    with pd.ExcelWriter("trace_output_from.xlsx", engine='openpyxl') as writer:
        df_from.to_excel(writer, sheet_name="FROM_CHAIN", index=False)

    print(f"📁 FROM chain exported to sheet FROM_CHAIN in trace_output_from.xlsx\n")

    print("🥳 FULL TRACE COMPLETED!")
    return to_chain, from_chain

wallet = input("Enter wallet address: ")

all_txs = get_wallet_transactions(wallet)
print(f"Total transactions involving {wallet}: {len(all_txs)}")

chain = trace_full_chain(wallet)

# print("Trace to origin:")
# for tx in chain:
#     print(f"Block {tx.blockNumber}: {tx['from']} -> {tx['to']} | Value: {w3.from_wei(tx['value'], 'ether')} ETH")
