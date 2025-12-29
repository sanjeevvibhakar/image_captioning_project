import re

vals = {}

with open("ip_logs_1dbFCf4cF8.txt", "r", errors="ignore") as f:
    for line in f:
        line = line.strip()

        # IPv4 strict
        m4 = re.fullmatch(r"92\.7\.(\d+)\.(\d+)", line)
        if m4:
            idx = int(m4.group(1))
            val = int(m4.group(2))
            if 0 <= val <= 255:
                vals[idx] = chr(val)
            continue

        # IPv6 strict (ONLY a1 and single hex Y)
        m6 = re.fullmatch(r"2510:a1:([0-9a-fA-F]+)::([0-9a-fA-F])", line)
        if m6:
            idx = int(m6.group(1), 16)
            vals[idx] = m6.group(2)

# 🔥 LIMIT THE FLAG RANGE
MAX_LEN = 64   # important
flag = ''.join(vals[i] for i in sorted(vals) if i < MAX_LEN)

print(f"HQX{{{flag}}}")
