from web3 import Web3
import networkx as nx
import matplotlib.pyplot as plt
from matplotlib import cm
import numpy as np
from reportlab.platypus import SimpleDocTemplate, Paragraph, Spacer
from reportlab.lib.styles import getSampleStyleSheet
from reportlab.lib.pagesizes import A4
from reportlab.lib import colors
from matplotlib.colors import Normalize


# Connect Ganache / RPC
w3 = Web3(Web3.HTTPProvider("http://127.0.0.1:7545"))


# ---------------------------------------------------------
#   FRAUD / SUSPICION CHECK + RISK SCORE
# ---------------------------------------------------------
def is_suspicious(tx):
    value_eth = float(w3.from_wei(tx["value"], "ether"))

    risk_score = 0
    reason = None

    if value_eth > 50:
        risk_score += 70
        reason = "High Value"

    if tx["from"].lower().startswith("0x0000"):
        risk_score += 90
        reason = "Zero Address Source"

    return (risk_score > 0), reason, risk_score


# ---------------------------------------------------------
#   GET ALL TX FOR SPECIFIC WALLET
# ---------------------------------------------------------
def get_wallet_transactions(wallet):
    wallet_txs = []
    latest_block = w3.eth.block_number

    for block_num in range(latest_block + 1):
        block = w3.eth.get_block(block_num, full_transactions=True)

        for tx in block.transactions:
            if tx["from"] == wallet or tx["to"] == wallet:
                wallet_txs.append(tx)

    return wallet_txs


# ---------------------------------------------------------
#   PDF REPORT
# ---------------------------------------------------------
def generate_pdf_report(wallet, suspicious_events):
    file_name = f"suspicious_report_{wallet[:8]}.pdf"

    styles = getSampleStyleSheet()
    doc = SimpleDocTemplate(file_name, pagesize=A4)
    story = []

    story.append(Paragraph("<b>Suspicious Transaction Report</b>", styles["Title"]))
    story.append(Spacer(1, 20))

    if not suspicious_events:
        story.append(Paragraph("No suspicious events detected.", styles["BodyText"]))
    else:
        for event in suspicious_events:
            txt = f"""
            <b>Suspicious Type:</b> {event['type']}<br/>
            <b>Block:</b> {event['block']}<br/>
            <b>From:</b> {event['from']}<br/>
            <b>To:</b> {event['to']}<br/>
            <b>Value (ETH):</b> {event['value']}<br/>
            <b>Risk Score:</b> {event['risk']} / 100<br/>
            """
            story.append(Paragraph(txt, styles["BodyText"]))
            story.append(Spacer(1, 15))

    # Heatmap Legend
    legend_text = ""
    
    story.append(Paragraph(legend_text, styles["BodyText"]))

    doc.build(story)
    print(f"📄 PDF Saved: {file_name}")
    return file_name


# ---------------------------------------------------------
#   TRACE + GRAPH + HEATMAP + REPORT
# ---------------------------------------------------------
def trace_and_visualize(wallet):

    print(f"\n🔍 Tracing wallet: {wallet}")

    G = nx.DiGraph()

    suspicious_events = []
    visited_wallets = set()
    visited_blocks = set()
    queue = [wallet]

    while queue:

        current = queue.pop(0)

        if current in visited_wallets:
            print(f"⚠ Loop detected: {current}")
            suspicious_events.append({
                "type": "Loop Detected",
                "block": None,
                "from": current,
                "to": current,
                "value": 0,
                "risk": 40
            })
            continue

        visited_wallets.add(current)
        txs = get_wallet_transactions(current)

        for tx in txs:

            block = tx.blockNumber
            from_w = tx["from"]
            to_w = tx["to"]
            value_eth = float(w3.from_wei(tx["value"], "ether"))

            if block in visited_blocks:
                suspicious_events.append({
                    "type": "Repeated Block",
                    "block": block,
                    "from": from_w,
                    "to": to_w,
                    "value": value_eth,
                    "risk": 30
                })
                continue

            visited_blocks.add(block)

            G.add_edge(from_w, to_w, label=f"{value_eth} ETH\nBlock {block}")

            suspicious, reason, risk_score = is_suspicious(tx)
            if suspicious:
                suspicious_events.append({
                    "type": reason,
                    "block": block,
                    "from": from_w,
                    "to": to_w,
                    "value": value_eth,
                    "risk": risk_score
                })

            if from_w not in visited_wallets:
                queue.append(from_w)
            if to_w not in visited_wallets:
                queue.append(to_w)

    # ----------------------------------------------------
    #  RISK HEATMAP
    # ----------------------------------------------------
    print("\n🔥 Creating Risk Heatmap...")

    heatmap_nodes = list(G.nodes())
    risk_scores = []

    for node in heatmap_nodes:
        score = sum(ev["risk"] for ev in suspicious_events if ev["from"] == node or ev["to"] == node)
        risk_scores.append(score)

    fig, ax = plt.subplots(figsize=(12, 4))

    cmap = cm.inferno
    norm = Normalize(vmin=min(risk_scores), vmax=max(risk_scores))

    heatmap = ax.imshow([risk_scores], cmap=cmap, norm=norm, aspect="auto")

    ax.set_xticks(range(len(heatmap_nodes)))
    ax.set_xticklabels([n[:6] for n in heatmap_nodes], rotation=90)
    ax.set_yticks([])

    plt.title("Wallet Risk Heatmap")

    # Add colorbar (LEGEND)
    cbar = plt.colorbar(heatmap)
    cbar.set_label("Risk Level (0 - 100)")

    heatmap_file = f"risk_heatmap_{wallet[:8]}.png"
    plt.savefig(heatmap_file, dpi=300, bbox_inches="tight")
    plt.show()

    print(f"🔥 Heatmap saved as {heatmap_file}")

    # ----------------------------------------------------
    # GRAPH VISUALIZATION
    # ----------------------------------------------------
    print("\n📊 Creating Network Graph...")

    plt.figure(figsize=(20, 14))
    pos = nx.spring_layout(G, k=0.7, iterations=40)

    node_colors = []
    for n in G.nodes():
        score = sum(ev["risk"] for ev in suspicious_events if ev["from"] == n or ev["to"] == n)
        node_colors.append(score)

    nx.draw(
        G, pos,
        with_labels=True,
        node_color=node_colors,
        cmap=cm.inferno,
        node_size=2800,
        font_size=7,
        arrows=True,
        arrowsize=20,
        width=1.5,
        edge_color="gray"
    )

    edge_labels = nx.get_edge_attributes(G, "label")
    nx.draw_networkx_edge_labels(G, pos, edge_labels=edge_labels, font_size=6)

    graph_img = f"graph_{wallet[:8]}.png"
    plt.savefig(graph_img, dpi=300)
    plt.show()

    print(f"🖼 Graph saved as {graph_img}")

    # ----------------------------------------------------
    # PDF REPORT
    # ----------------------------------------------------
    pdf_file = generate_pdf_report(wallet, suspicious_events)

    print("\n🎉 DONE")
    print(f"➡ Graph: {graph_img}")
    print(f"➡ Heatmap: {heatmap_file}")
    print(f"➡ Report: {pdf_file}")


# ---------------------------------------------------------
#   MAIN
# ---------------------------------------------------------
wallet = input("Enter wallet: ").strip()
trace_and_visualize(wallet)
