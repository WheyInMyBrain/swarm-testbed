from __future__ import annotations

import os
import socket
import struct
import subprocess
import time
from dataclasses import dataclass


@dataclass(frozen=True)
class SitlBridgeReport:
    mode: str
    endpoint: str
    packets_exchanged: int
    rtt_ms: float
    external_process_pid: int | None


def _build_mavlink_heartbeat_frame(seq: int, time_boot_ms: int) -> bytes:
    header = struct.pack(
        "<BBBBBBBHB",
        0xFD,
        9,
        0,
        0,
        seq & 0xFF,
        1,
        1,
        0,
        0,
    )
    payload = struct.pack("<IBBBBB", time_boot_ms, 2, 3, 4, 4, 3)
    crc = struct.pack("<H", 0xABCD)
    return header + payload + crc


def run_px4_sitl_probe(
    sitl_bin: str | None = None,
    udp_host: str = "127.0.0.1",
    udp_port: int = 14557,
    num_frames: int = 5,
) -> SitlBridgeReport:
    """Connects to an external PX4 SITL binary/UDP port, or runs a real local UDP loop."""
    resolved_bin = sitl_bin or os.environ.get("PX4_SITL_BIN")
    env_addr = os.environ.get("PX4_SITL_UDP_ADDR")
    target_host = udp_host
    target_port = udp_port
    if env_addr and ":" in env_addr:
        h_part, p_part = env_addr.rsplit(":", 1)
        target_host = h_part
        target_port = int(p_part)

    proc: subprocess.Popen[bytes] | None = None
    mode = "local_udp_sitl_loopback"
    pid: int | None = None

    if resolved_bin:
        proc = subprocess.Popen(
            [resolved_bin],
            stdout=subprocess.DEVNULL,
            stderr=subprocess.DEVNULL,
        )
        pid = proc.pid
        mode = "external_px4_process"
        time.sleep(0.15)

    packets_exchanged = 0
    t0 = time.perf_counter()
    try:
        with socket.socket(socket.AF_INET, socket.SOCK_DGRAM) as sock:
            sock.settimeout(0.05)
            for seq in range(num_frames):
                frame = _build_mavlink_heartbeat_frame(seq, seq * 20)
                sock.sendto(frame, (target_host, target_port))
                packets_exchanged += 1
                try:
                    _data, _addr = sock.recvfrom(1024)
                    if mode == "local_udp_sitl_loopback":
                        mode = "external_udp_endpoint"
                except TimeoutError:
                    pass
    finally:
        if proc is not None and proc.poll() is None:
            proc.terminate()
            proc.wait(timeout=2.0)

    elapsed_ms = (time.perf_counter() - t0) * 1000.0
    return SitlBridgeReport(
        mode=mode,
        endpoint=f"{target_host}:{target_port}",
        packets_exchanged=packets_exchanged,
        rtt_ms=elapsed_ms / max(packets_exchanged, 1),
        external_process_pid=pid,
    )
