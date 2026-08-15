from scapy.all import sniff
from collections import defaultdict, deque
import numpy as np
import joblib
from feature_extractor import extract_115_features

# LOAD SCALER
scaler = joblib.load("data/processed/scaler.pkl")

flows = defaultdict(lambda: deque(maxlen=100))

def get_flow_key(pkt):
    try:
        return (pkt[1].src, pkt[1].dst, pkt.proto)
    except:
        return None

def process_packet(pkt):
    key = get_flow_key(pkt)
    if key:
        flows[key].append({
            "len": len(pkt),
            "time": pkt.time
        })

def start_sniffing():
    sniff(prn=process_packet, store=False)

def get_live_features():
    for key, packets in flows.items():
        if len(packets) >= 20:
            features = extract_115_features(packets)
            features = scaler.transform([features])
            return features
    return None