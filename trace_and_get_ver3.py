#!/usr/bin/env python3
"""
trace_with_xgb_full.py
Single-file tool as requested.
"""

import os
import sys
from collections import defaultdict, deque
import joblib
import networkx as nx
import matplotlib.pyplot as plt
from matplotlib import cm
from matplotlib.colors import Normalize
import numpy as np
from reportlab.platypus import SimpleDocTemplate, Paragraph, Spacer
from reportlab.lib.styles import getSampleStyleSheet
from reportlab.lib.pagesizes import A4
import pandas as pd
from web3 import Web3

# ---------- CONFIG ----------
RPC = "http://127.0.0.1:7545"
MODEL_PATH = "eth_fraud_xgb_model.pkl"   # joblib dump of trained model
MAX_BLOCK_SCAN = None  # None => scan all blocks; set to int to limit
ML_PROB_THRESHOLD = 0.5  # probability above which a wallet is considered ML-flagged
MAX_BFS_NODES = 500      # safety limit

# ---------- connect ----------
w3 = Web3(Web3.HTTPProvider(RPC))
if not w3.is_connected():
    print("ERROR: cannot connect to RPC at", RPC)
    sys.exit(1)

# ---------- helpers: blockchain scan ----------
def scan_blocks(limit_blocks=None):
    """Return addr_map: address -> list of txs touching it"""
    latest = w3.eth.block_number
    last = latest if limit_blocks is None else min(latest, limit_blocks - 1)
    addr_map = defaultdict(list)
    for b in range(last + 1):
        block = w3.eth.get_block(b, full_transactions=True)
        for tx in block.transactions:
            f = tx.get("from") if hasattr(tx, "get") else tx["from"]
            t = tx.get("to") if hasattr(tx, "get") else tx["to"]
            if f:
                addr_map[f.lower()].append(tx)
            if t:
                addr_map[t.lower()].append(tx)
    return addr_map

def get_wallet_transactions_from_map(addr_map, wallet):
    return addr_map.get(wallet.lower(), [])

# ---------- features (wallet-level) ----------
def compute_wallet_features(address, addr_map=None):
    """
    Compute wallet-level aggregated features.
    Returns dict of canonical features the model is likely to expect.
    """
    addr = address.lower()
    txs = get_wallet_transactions_from_map(addr_map, addr) if addr_map is not None else []
    total_in = total_out = 0.0
    count_in = count_out = 0
    peers = set()
    values = []
    timestamps = []

    for tx in txs:
        try:
            v = float(w3.from_wei(tx.get("value", 0), "ether")) if tx.get("value", None) is not None else 0.0
        except Exception:
            v = 0.0
        values.append(v)
        f = tx.get("from")
        t = tx.get("to")
        if t and t.lower() == addr:
            total_in += v; count_in += 1
            if f: peers.add(f.lower())
        if f and f.lower() == addr:
            total_out += v; count_out += 1
            if t: peers.add(t.lower())
        # optional timestamp
        try:
            ts = w3.eth.get_block(tx.blockNumber).timestamp
            timestamps.append(ts)
        except Exception:
            pass

    tx_count = len(txs)
    unique_peers = len(peers)
    avg_value = float(np.mean(values)) if values else 0.0
    std_value = float(np.std(values)) if values else 0.0
    in_out_ratio = float(total_in / (total_out + 1e-9)) if total_out > 0 else (total_in if total_in > 0 else 0.0)
    mean_time_delta = 0.0
    timestamps = sorted(timestamps)
    if len(timestamps) >= 2:
        mean_time_delta = float(np.mean(np.diff(timestamps)))

    return {
        "tx_count": tx_count,
        "count_in": count_in,
        "count_out": count_out,
        "total_in": total_in,
        "total_out": total_out,
        "unique_peers": unique_peers,
        "avg_value": avg_value,
        "std_value": std_value,
        "in_out_ratio": in_out_ratio,
        "mean_time_delta": mean_time_delta
    }

def build_model_row(address, expected_features, addr_map):
    """Return a DataFrame row aligned to expected_features if provided, else canonical DF."""
    feats = compute_wallet_features(address, addr_map=addr_map)
    if expected_features is None:
        return pd.DataFrame([feats]), list(feats.keys())
    row = []
    for f in expected_features:
        if f in feats:
            row.append(feats[f])
        else:
            # try some aliases
            alias = {
                "num_tx": "tx_count",
                "num_transactions": "tx_count",
                "incoming_txs": "count_in",
                "outgoing_txs": "count_out",
                "total_in_value": "total_in",
                "total_out_value": "total_out",
                "mean_tx_value": "avg_value",
                "std_tx_value": "std_value",
            }
            if f in alias and alias[f] in feats:
                row.append(feats[alias[f]])
            else:
                row.append(0.0)
    return pd.DataFrame([row], columns=expected_features), expected_features

# ---------- load model with robust prob extraction ----------
def load_model(path):
    if not os.path.isfile(path):
        print("Model not found:", path); sys.exit(1)
    model = joblib.load(path)
    # determine feature names if present
    if hasattr(model, "feature_names_in_"):
        expected = list(model.feature_names_in_)
    else:
        expected = None
    return model, expected

def model_predict_proba(model, df_row):
    """Return probability of positive class (fraud) as float in [0,1]."""
    # prefer predict_proba
    try:
        if hasattr(model, "predict_proba"):
            proba = model.predict_proba(df_row)[0]
            # if binary prob array, return class 1 prob
            if len(proba) == 2:
                return float(proba[1])
            # else return max? fallback:
            return float(np.max(proba))
    except Exception as e:
        # continue to other fallbacks
        pass
    # fallback: decision_function -> convert via sigmoid
    try:
        if hasattr(model, "decision_function"):
            score = float(model.decision_function(df_row)[0])
            prob = 1.0 / (1.0 + np.exp(-score))
            return float(prob)
    except Exception:
        pass
    # fallback: xgboost booster raw_predict
    try:
        # if it's an sklearn wrapper with get_booster
        if hasattr(model, "get_booster"):
            booster = model.get_booster()
            dmat = xgb.DMatrix(df_row.values)
            preds = booster.predict(dmat)
            # if preds are raw margin or probabilities; for binary, preds is prob
            return float(preds[0])
    except Exception:
        pass
    # last resort: predict (0 or 1)
    try:
        p = int(model.predict(df_row)[0])
        return float(p)
    except Exception:
        return 0.0

# ---------- simple rule-based per-tx scoring ----------
def rule_based_risk_for_tx(tx):
    v = 0.0
    try:
        v = float(w3.from_wei(tx.get("value", 0), "ether")) if tx.get("value", None) is not None else 0.0
    except Exception:
        v = 0.0
    score = 0.0
    reasons = []
    if v > 50:
        score += 60; reasons.append("High value tx")
    if str(tx.get("from","")).lower().startswith("0x0000"):
        score += 80; reasons.append("zero-like from")
    if 0 < v < 0.001:
        score += 5; reasons.append("tiny tx")
    return score, reasons

# ---------- main pipeline ----------
def trace_and_flag(seed_wallet, model_path=MODEL_PATH, max_nodes=MAX_BFS_NODES, ml_threshold=ML_PROB_THRESHOLD):
    seed = seed_wallet.lower()
    # load model
    model, expected = load_model(model_path)
    print("Model loaded. Expected features:", expected if expected is not None else "(none)")

    print("Scanning blockchain into memory (addr->txs). This may take a while for many blocks...")
    addr_map = scan_blocks(limit_blocks=MAX_BLOCK_SCAN)

    # BFS around seed
    q = deque([seed])
    visited = set()
    G = nx.DiGraph()
    suspicious_events = []           # list of rule-based events
    wallet_rule_risk = defaultdict(float)
    wallets_encountered = set()

    # we will compute ML prob for wallets we pop
    wallet_ml_prob = {}

    nodes_processed = 0
    while q and nodes_processed < max_nodes:
        a = q.popleft()
        if a in visited:
            continue
        visited.add(a)
        nodes_processed += 1
        wallets_encountered.add(a)

        # compute ML features and predict
        df_row, feat_names = build_model_row(a, expected, addr_map)
        try:
            prob = model_predict_proba(model, df_row)
        except Exception as e:
            print("Model error for", a, e)
            prob = 0.0
        wallet_ml_prob[a] = float(prob)

        # look at txs touching a
        txs = get_wallet_transactions_from_map(addr_map, a)
        for tx in txs:
            f = tx.get("from"); t = tx.get("to")
            if f and t:
                G.add_edge(f.lower(), t.lower(), label=f"{float(w3.from_wei(tx.get('value',0),'ether'))} ETH | blk {tx.blockNumber}")
            # rule risk
            rscore, reasons = rule_based_risk_for_tx(tx)
            if rscore > 0:
                suspicious_events.append({
                    "type": "; ".join(reasons),
                    "block": tx.blockNumber,
                    "from": f,
                    "to": t,
                    "value": float(w3.from_wei(tx.get("value",0),'ether')) if tx.get("value",None) is not None else 0.0,
                    "risk": rscore
                })
                if f: wallet_rule_risk[f.lower()] += rscore
                if t: wallet_rule_risk[t.lower()] += rscore
            # BFS expand
            if f and f.lower() not in visited:
                q.append(f.lower())
            if t and t.lower() not in visited:
                q.append(t.lower())

    # ---------- determine flagged wallets by "majority of outgoing txs go to ML-flagged wallets" ----------
    flagged_wallets = set()
    wallet_outgoing = {}  # addr -> list of its outgoing tx objects
    for w in wallets_encountered:
        txs = [tx for tx in get_wallet_transactions_from_map(addr_map, w) if tx.get("from") and tx.get("from").lower() == w]
        wallet_outgoing[w] = txs
        if not txs:
            continue
        # count how many of outgoing txs go to wallets with ml_prob > ml_threshold
        count_flagged_dest = 0
        for tx in txs:
            dest = tx.get("to")
            if dest and wallet_ml_prob.get(dest.lower(), 0.0) > ml_threshold:
                count_flagged_dest += 1
        frac = count_flagged_dest / len(txs)
        if frac > 0.5:  # majority
            flagged_wallets.add(w)

    # ---------- assign risk score to flagged wallets ----------
    # combine ML prob (scaled 0..100) and normalized rule-based score
    nodes = list(G.nodes())
    ml_scores = [wallet_ml_prob.get(n, 0.0) for n in nodes]
    rule_scores = [wallet_rule_risk.get(n, 0.0) for n in nodes]
    # normalize rule scores safely
    rule_max = max(rule_scores) if rule_scores else 1.0
    if rule_max == 0:
        rule_norm = [0.0 for _ in rule_scores]
    else:
        rule_norm = [(r / rule_max) * 100.0 for r in rule_scores]
    final_risk = [0.6 * (m * 100.0) + 0.4 * rn for m, rn in zip(ml_scores, rule_norm)]

    # create mapping node -> risk
    node_risk_map = {n: final_risk[idx] for idx, n in enumerate(nodes)}
    # but only wallets that are flagged get a positive "flagged risk" in a separate dict
    flagged_report = []
    for w in sorted(flagged_wallets):
        ml_p = wallet_ml_prob.get(w, 0.0)
        rule_r = wallet_rule_risk.get(w, 0.0)
        # flagged risk: emphasize ML probability
        risk_value = 0.7 * (ml_p * 100.0) + 0.3 * ((rule_r / rule_max) * 100.0 if rule_max>0 else 0.0)
        flagged_report.append({"wallet": w, "ml_prob": ml_p, "rule_score": rule_r, "flagged_risk": risk_value})

    # ---------- Heatmap (wallet-level) ----------
    heatmap_nodes = nodes
    risk_vals = final_risk if final_risk else [0.0]
    fig, ax = plt.subplots(figsize=(max(8, len(heatmap_nodes)*0.2), 3))
    cmap = cm.inferno
    norm = Normalize(vmin=min(risk_vals), vmax=max(risk_vals))
    ax.imshow([risk_vals], aspect="auto", cmap=cmap, norm=norm)
    ax.set_xticks(range(len(heatmap_nodes)))
    ax.set_xticklabels([n[:8] for n in heatmap_nodes], rotation=90, fontsize=7)
    ax.set_yticks([])
    ax.set_title("Wallet Risk Heatmap (combined ML + rule)")
    cbar = fig.colorbar(cm.ScalarMappable(norm=norm, cmap=cmap), ax=ax, orientation='vertical', pad=0.02)
    cbar.set_label("Risk (0..100)")
    heatmap_file = f"risk_heatmap_{seed[:8]}.png"
    plt.tight_layout()
    plt.savefig(heatmap_file, dpi=200, bbox_inches="tight")
    plt.show()

    # ---------- Graph (interactive) ----------
    plt.figure(figsize=(14, 10))
    pos = nx.spring_layout(G, k=0.6, iterations=60)
    node_color_vals = [ node_risk_map.get(n, 0.0) for n in nodes ]
    nx.draw_networkx_nodes(G, pos, node_size=800, node_color=node_color_vals, cmap=cm.inferno)
    nx.draw_networkx_labels(G, pos, font_size=8)
    nx.draw_networkx_edges(G, pos, arrowstyle='->', arrowsize=12, width=1.0, edge_color='gray')
    edge_labels = nx.get_edge_attributes(G, "label")
    nx.draw_networkx_edge_labels(G, pos, edge_labels=edge_labels, font_size=6)
    plt.title(f"Transaction Graph (seed {seed}) - Node color = combined risk")
    graph_file = f"graph_{seed[:8]}.png"
    plt.savefig(graph_file, dpi=200, bbox_inches="tight")
    plt.show()

    # ---------- PDF report ----------
    pdf_name = f"suspicious_report_{seed[:8]}.pdf"
    styles = getSampleStyleSheet()
    doc = SimpleDocTemplate(pdf_name, pagesize=A4)
    story = []
    story.append(Paragraph(f"<b>ML + Rule Suspicious Report - {seed}</b>", styles["Title"]))
    story.append(Spacer(1,12))
    if not flagged_report:
        story.append(Paragraph("No wallets flagged by majority-rule in the scanned chain.", styles["BodyText"]))
    else:
        story.append(Paragraph("<b>Flagged wallets (majority of outgoing txs go to ML-flagged wallets)</b>", styles["Heading2"]))
        for item in flagged_report:
            story.append(Paragraph(f"Wallet: {item['wallet']} — flagged_risk: {item['flagged_risk']:.2f} — ML prob: {item['ml_prob']:.4f} — rule_score: {item['rule_score']:.2f}", styles["BodyText"]))
            story.append(Spacer(1,6))
    story.append(Spacer(1,12))
    story.append(Paragraph("<b>Legend</b>", styles["Heading2"]))
    story.append(Paragraph("Heatmap/node color scale: 0 (low) -> 100 (high). Final risk = 0.6*(ML_prob*100) + 0.4*(normalized rule score).", styles["BodyText"]))
    doc.build(story)
    print("Saved outputs:")
    print(" - heatmap:", heatmap_file)
    print(" - graph:", graph_file)
    print(" - pdf:", pdf_name)

    return {
        "heatmap": heatmap_file,
        "graph": graph_file,
        "pdf": pdf_name,
        "flagged": flagged_report,
        "wallet_ml_prob": wallet_ml_prob,
        "wallet_rule_scores": dict(wallet_rule_risk)
    }

# ---------- CLI ----------
if __name__ == "__main__":
    if not os.path.isfile(MODEL_PATH):
        print("Model file not found:", MODEL_PATH)
        print("Train a model and save with joblib.dump(model, MODEL_PATH)")
        sys.exit(1)
    seed = input("Enter seed wallet address (use Ganache account): ").strip()
    if not seed:
        print("Please provide a wallet address.")
        sys.exit(1)
    out = trace_and_flag(seed, model_path=MODEL_PATH)
    print("Done.")
