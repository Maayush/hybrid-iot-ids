import os
import time

def simulate_attack():
    print("Starting attack simulation...")

    # Ping flood (safe demo)
    for i in range(50):
        os.system("ping -n 1 8.8.8.8 > nul")
        time.sleep(0.05)

    print("Attack simulation done")