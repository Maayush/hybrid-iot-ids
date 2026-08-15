import json
import time
from collections import defaultdict

import paho.mqtt.client as mqtt
from scapy.all import sniff, IP, TCP, UDP

BROKER_HOST = "localhost"
BROKER_PORT = 1883
TOPIC = "hybrid_iot/live"
INTERFACE = None
PUBLISH_INTERVAL = 5

client = mqtt.Client(mqtt.CallbackAPIVersion.VERSION2)
client.connect(BROKER_HOST, BROKER_PORT, 60)
client.loop_start()

flows = defaultdict(lambda: {
    "packet_count": 0,
    "byte_count": 0,
    "syn_count": 0,
    "ack_count": 0,
    "udp_count": 0,
    "tcp_count": 0,
    "start_time": None,
    "last_time": None,
    "dst_port": 0,
    "src_port": 0,
})


def flow_key(pkt):
    if IP not in pkt:
        return None
    src = pkt[IP].src
    dst = pkt[IP].dst
    proto = pkt[IP].proto
    sport = 0
    dport = 0
    if TCP in pkt:
        sport = int(pkt[TCP].sport)
        dport = int(pkt[TCP].dport)
    elif UDP in pkt:
        sport = int(pkt[UDP].sport)
        dport = int(pkt[UDP].dport)
    return (src, dst, proto, sport, dport)


def update_flow(pkt):
    key = flow_key(pkt)
    if key is None:
        return

    now = time.time()
    size = len(pkt)
    flow = flows[key]

    if flow["start_time"] is None:
        flow["start_time"] = now
    flow["last_time"] = now
    flow["packet_count"] += 1
    flow["byte_count"] += size

    if TCP in pkt:
        flow["tcp_count"] += 1
        flow["src_port"] = int(pkt[TCP].sport)
        flow["dst_port"] = int(pkt[TCP].dport)
        flags = pkt[TCP].flags
        if flags & 0x02:
            flow["syn_count"] += 1
        if flags & 0x10:
            flow["ack_count"] += 1
    elif UDP in pkt:
        flow["udp_count"] += 1
        flow["src_port"] = int(pkt[UDP].sport)
        flow["dst_port"] = int(pkt[UDP].dport)


def build_feature_payload(key, flow):
    duration = max((flow["last_time"] or time.time()) - (flow["start_time"] or time.time()), 1e-6)
    packet_rate = flow["packet_count"] / duration
    byte_rate = flow["byte_count"] / duration
    avg_packet_size = flow["byte_count"] / max(flow["packet_count"], 1)
    syn_ratio = flow["syn_count"] / max(flow["tcp_count"], 1)
    ack_ratio = flow["ack_count"] / max(flow["tcp_count"], 1)
    udp_ratio = flow["udp_count"] / max(flow["packet_count"], 1)
    tcp_ratio = flow["tcp_count"] / max(flow["packet_count"], 1)

    features = [
        round(duration, 6),
        round(flow["packet_count"], 6),
        round(flow["byte_count"], 6),
        round(packet_rate, 6),
        round(byte_rate, 6),
        round(avg_packet_size, 6),
        round(syn_ratio, 6),
        round(ack_ratio, 6),
        round(udp_ratio, 6),
        round(tcp_ratio, 6),
        round(flow["src_port"], 6),
        round(flow["dst_port"], 6),
    ]

    src, dst, proto, sport, dport = key
    proto_name = "TCP" if flow["tcp_count"] > 0 else "UDP" if flow["udp_count"] > 0 else str(proto)

    return {
        "source": "live_capture",
        "timestamp": time.strftime("%Y-%m-%d %H:%M:%S"),
        "src_ip": src,
        "dst_ip": dst,
        "protocol": proto_name,
        "src_port": sport,
        "dst_port": dport,
        "features": features,
        "feature_names": [
            "flow_duration",
            "packet_count",
            "byte_count",
            "packet_rate",
            "byte_rate",
            "avg_packet_size",
            "syn_ratio",
            "ack_ratio",
            "udp_ratio",
            "tcp_ratio",
            "src_port",
            "dst_port",
        ]
    }


def publish_snapshot():
    now = time.time()
    removable = []
    for key, flow in flows.items():
        if flow["last_time"] is None:
            continue
        if now - flow["last_time"] <= PUBLISH_INTERVAL:
            payload = build_feature_payload(key, flow)
            client.publish(TOPIC, json.dumps(payload))
            print("published:", payload)
        if now - flow["last_time"] > 60:
            removable.append(key)
    for key in removable:
        del flows[key]


last_publish = time.time()


def packet_handler(pkt):
    global last_publish
    update_flow(pkt)
    if time.time() - last_publish >= PUBLISH_INTERVAL:
        publish_snapshot()
        last_publish = time.time()


if __name__ == "__main__":
    print(f"Capturing live packets on interface: {INTERFACE or 'default'}")
    print(f"Publishing flow features to mqtt://{BROKER_HOST}:{BROKER_PORT} topic={TOPIC}")
    sniff(iface=INTERFACE, prn=packet_handler, store=False)
