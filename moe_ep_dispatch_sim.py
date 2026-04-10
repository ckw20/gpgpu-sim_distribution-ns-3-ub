#!/usr/bin/env python3
"""
MoE Expert-Parallelism Dispatch Simulator: Unicast vs Multicast

Models the token dispatch phase of MoE inference with Expert Parallelism (EP),
comparing unicast (one copy per destination) against multicast (single source
injection, network-level replication).

Built on top of GPGPU-Sim's intersim2 interconnect concepts (flit-based
packet switching, crossbar/switch topology, credit-based flow control).

Hardware target: 8x NVIDIA H100 SXM connected via NVSwitch (HGX H100).
"""

import heapq
import random
import math
from dataclasses import dataclass, field
from typing import List, Dict, Tuple

# ---------------------------------------------------------------------------
# Hardware & model parameters
# ---------------------------------------------------------------------------

@dataclass
class HardwareConfig:
    num_gpus: int = 8
    nvlink_bw_GBps: float = 450.0      # per-direction per-GPU (GB/s)
    nvswitch_lat_ns: float = 800.0      # one-hop switch latency
    hbm_bw_GBps: float = 3350.0        # HBM3 bandwidth per GPU
    nvlink_overhead_ns: float = 5.0     # per-packet NVLink protocol overhead

@dataclass
class MoEConfig:
    num_experts: int = 8
    experts_per_gpu: int = 1            # EP = num_experts
    hidden_dim: int = 7168              # e.g. DeepSeek-V2 scale
    dtype_bytes: int = 2                # BF16
    total_tokens: int = 2048
    top_k: int = 2
    expert_ffn_flops: float = 0.0      # filled in post-init

    @property
    def token_bytes(self) -> int:
        return self.hidden_dim * self.dtype_bytes

    @property
    def tokens_per_gpu(self) -> int:
        return self.total_tokens // 8   # evenly distributed

# ---------------------------------------------------------------------------
# Analytical + light event-driven simulation
# ---------------------------------------------------------------------------

@dataclass
class _PktArrival:
    time_ns: float
    size_bytes: int
    birth_ns: float

    def __lt__(self, other):
        return self.time_ns < other.time_ns


def _serial_ns(size_bytes: int, bw_GBps: float) -> float:
    return size_bytes / bw_GBps          # bytes / (GB/s) = ns


def _simulate_dispatch(hw: HardwareConfig, moe: MoEConfig, mode: str,
                       seed: int = 42) -> Dict:
    """
    Simulate one EP-dispatch of a full batch.
    mode: 'unicast' or 'multicast'
    Returns dict of metrics.
    """
    rng = random.Random(seed)
    G = hw.num_gpus
    tpg = moe.tokens_per_gpu
    K = moe.top_k
    tok_bytes = moe.token_bytes
    pkt_serial = _serial_ns(tok_bytes, hw.nvlink_bw_GBps)
    pkt_overhead = hw.nvlink_overhead_ns

    # ---- routing: for each (gpu, token) pick top-k experts uniformly ----
    # routes[src_gpu][token_idx] = list of expert ids
    routes: List[List[List[int]]] = []
    for g in range(G):
        gpu_routes = []
        for _ in range(tpg):
            chosen = rng.sample(range(moe.num_experts), K)
            gpu_routes.append(chosen)
        routes.append(gpu_routes)

    # expert j lives on GPU j (EP = num_experts, 1 expert/GPU)
    def expert_gpu(eid: int) -> int:
        return eid

    # ---- build per-source injection schedule & per-dest arrival list ----
    inj_time = [0.0] * G           # next-available injection slot per GPU
    inj_bytes = [0] * G
    inj_pkts = [0] * G
    hbm_reads = [0] * G

    dst_arrivals: List[List[_PktArrival]] = [[] for _ in range(G)]

    for src in range(G):
        for tid, experts in enumerate(routes[src]):
            remote_dsts = [expert_gpu(e) for e in experts if expert_gpu(e) != src]
            if not remote_dsts:
                continue

            if mode == 'unicast':
                for dst in remote_dsts:
                    inject_start = inj_time[src]
                    inject_done = inject_start + pkt_serial + pkt_overhead
                    inj_time[src] = inject_done
                    inj_bytes[src] += tok_bytes
                    inj_pkts[src] += 1
                    hbm_reads[src] += tok_bytes

                    arrive = inject_done + hw.nvswitch_lat_ns
                    dst_arrivals[dst].append(
                        _PktArrival(arrive, tok_bytes, inject_start))

            else:  # multicast
                inject_start = inj_time[src]
                inject_done = inject_start + pkt_serial + pkt_overhead
                inj_time[src] = inject_done
                inj_bytes[src] += tok_bytes
                inj_pkts[src] += 1
                hbm_reads[src] += tok_bytes

                for dst in remote_dsts:
                    arrive = inject_done + hw.nvswitch_lat_ns
                    dst_arrivals[dst].append(
                        _PktArrival(arrive, tok_bytes, inject_start))

    # ---- ejection simulation (serial per destination port) ----
    eject_done = [0.0] * G
    eject_bytes = [0] * G
    eject_pkts = [0] * G
    pkt_latencies: List[float] = []

    for dst in range(G):
        arrivals = sorted(dst_arrivals[dst])
        port_free = 0.0
        for arr in arrivals:
            eject_start = max(arr.time_ns, port_free)
            eject_end = eject_start + pkt_serial + pkt_overhead
            port_free = eject_end
            eject_bytes[dst] += arr.size_bytes
            eject_pkts[dst] += 1
            pkt_latencies.append(eject_end - arr.birth_ns)
        eject_done[dst] = port_free

    # ---- aggregate metrics ----
    max_inj = max(inj_time)
    max_eject = max(eject_done)
    dispatch_ns = max(max_inj, max_eject)

    pkt_latencies.sort()
    n = len(pkt_latencies)

    return {
        'mode': mode,
        'dispatch_us': dispatch_ns / 1e3,
        'src_inject_us': max_inj / 1e3,
        'dst_eject_us': max_eject / 1e3,
        'total_inject_MB': sum(inj_bytes) / 1e6,
        'total_hbm_read_MB': sum(hbm_reads) / 1e6,
        'total_eject_MB': sum(eject_bytes) / 1e6,
        'total_inject_pkts': sum(inj_pkts),
        'total_eject_pkts': sum(eject_pkts),
        'avg_pkt_lat_us': (sum(pkt_latencies) / n) / 1e3 if n else 0,
        'p99_pkt_lat_us': pkt_latencies[int(n * 0.99)] / 1e3 if n else 0,
        'per_gpu_inject_MB': max(inj_bytes) / 1e6,
        'per_gpu_eject_MB': max(eject_bytes) / 1e6,
    }

# ---------------------------------------------------------------------------
# Pretty-print comparison table
# ---------------------------------------------------------------------------

def _print_table(scenarios: List[Dict]):
    """Print a comparison table across scenarios."""
    print("=" * 100)
    print(f"{'Metric':<40}", end="")
    for s in scenarios:
        label = f"{s['label']}"
        print(f"{label:>20}", end="")
    print()
    print("-" * 100)

    rows = [
        ("Dispatch Latency (μs)",        'dispatch_us',       "{:.1f}"),
        ("  └ Source Inject Time (μs)",   'src_inject_us',     "{:.1f}"),
        ("  └ Dest Eject Time (μs)",      'dst_eject_us',      "{:.1f}"),
        ("Total Src Inject Traffic (MB)", 'total_inject_MB',   "{:.2f}"),
        ("Total HBM Read (MB)",          'total_hbm_read_MB', "{:.2f}"),
        ("Total Dest Eject Traffic (MB)", 'total_eject_MB',    "{:.2f}"),
        ("Total Injected Packets",       'total_inject_pkts', "{:,}"),
        ("Avg Packet Latency (μs)",      'avg_pkt_lat_us',    "{:.2f}"),
        ("P99 Packet Latency (μs)",      'p99_pkt_lat_us',    "{:.2f}"),
    ]

    for name, key, fmt in rows:
        print(f"{name:<40}", end="")
        for s in scenarios:
            val = s['result'][key]
            print(f"{fmt.format(val):>20}", end="")
        print()

    # delta row
    if len(scenarios) == 2:
        print("-" * 100)
        print(f"{'Multicast Improvement':<40}", end="")
        base = scenarios[0]['result']
        opt  = scenarios[1]['result']
        for key in ['dispatch_us', 'total_inject_MB', 'total_hbm_read_MB']:
            if base[key] > 0:
                pct = (base[key] - opt[key]) / base[key] * 100
                label_map = {
                    'dispatch_us': 'Latency',
                    'total_inject_MB': 'Inject Traffic',
                    'total_hbm_read_MB': 'HBM Reads',
                }
                print(f"  {label_map[key]}: -{pct:.1f}%", end="")
        print()

    print("=" * 100)


# ---------------------------------------------------------------------------
# Main: run scenarios and report
# ---------------------------------------------------------------------------

def main():
    hw = HardwareConfig()

    configs = [
        ("Top-2, 2048 tokens", MoEConfig(top_k=2, total_tokens=2048)),
        ("Top-2, 4096 tokens", MoEConfig(top_k=2, total_tokens=4096)),
        ("Top-4, 2048 tokens", MoEConfig(top_k=4, total_tokens=2048)),
        ("Top-4, 4096 tokens", MoEConfig(top_k=4, total_tokens=4096)),
        ("Top-8, 2048 tokens", MoEConfig(top_k=8, total_tokens=2048)),
    ]

    all_results = []

    for cfg_name, moe in configs:
        print(f"\n{'#' * 100}")
        print(f"# Scenario: {cfg_name}")
        print(f"# {moe.num_experts} experts, EP={moe.num_experts}, "
              f"hidden={moe.hidden_dim}, token={moe.token_bytes}B, "
              f"batch={moe.total_tokens}, top_k={moe.top_k}")
        print(f"# Hardware: {hw.num_gpus}x H100 via NVSwitch, "
              f"NVLink {hw.nvlink_bw_GBps} GB/s/dir, "
              f"switch lat {hw.nvswitch_lat_ns} ns")
        print(f"{'#' * 100}")

        r_uni = _simulate_dispatch(hw, moe, 'unicast')
        r_mcast = _simulate_dispatch(hw, moe, 'multicast')

        scenarios = [
            {'label': 'Unicast', 'result': r_uni},
            {'label': 'Multicast', 'result': r_mcast},
        ]
        _print_table(scenarios)

        all_results.append({
            'config': cfg_name,
            'unicast': r_uni,
            'multicast': r_mcast,
        })

    # ---- Summary table across all configs ----
    print(f"\n\n{'=' * 120}")
    print("SUMMARY: Multicast vs Unicast across configurations")
    print(f"{'=' * 120}")
    header = (f"{'Configuration':<28} │ {'Unicast':^17} │ {'Multicast':^17} │ "
              f"{'Inject↓':>8} {'HBM↓':>8} {'Lat↓':>8}")
    print(header)
    print(f"{'':─<28}─┼─{'':─<17}─┼─{'':─<17}─┼─{'':─<26}")
    for r in all_results:
        u = r['unicast']
        m = r['multicast']
        inj_pct = (u['total_inject_MB'] - m['total_inject_MB']) / u['total_inject_MB'] * 100
        hbm_pct = (u['total_hbm_read_MB'] - m['total_hbm_read_MB']) / u['total_hbm_read_MB'] * 100
        lat_pct = (u['dispatch_us'] - m['dispatch_us']) / u['dispatch_us'] * 100
        print(f"{r['config']:<28} │ {u['dispatch_us']:>7.1f} μs      │ "
              f"{m['dispatch_us']:>7.1f} μs      │ "
              f"{inj_pct:>6.1f}% {hbm_pct:>6.1f}% {lat_pct:>6.1f}%")
    print(f"{'=' * 120}")

    # ---- Compute-overlap analysis ----
    print("\n\nCOMPUTE-COMMUNICATION OVERLAP ANALYSIS (Top-4, 4096 tokens)")
    print("=" * 80)
    moe_t4 = MoEConfig(top_k=4, total_tokens=4096)
    r_u = _simulate_dispatch(hw, moe_t4, 'unicast')
    r_m = _simulate_dispatch(hw, moe_t4, 'multicast')

    expert_compute_us = 300.0  # typical H100 expert FFN for this batch size
    combine_us = r_u['dispatch_us']  # combine ≈ dispatch (reverse direction)

    for label, r in [("Unicast", r_u), ("Multicast", r_m)]:
        disp = r['dispatch_us']
        hidden = min(disp, expert_compute_us)
        exposed = max(0, disp - expert_compute_us)
        layer_time = expert_compute_us + exposed + combine_us
        overlap_pct = hidden / disp * 100 if disp > 0 else 100
        print(f"  {label}:")
        print(f"    Dispatch  = {disp:>8.1f} μs")
        print(f"    Compute   = {expert_compute_us:>8.1f} μs")
        print(f"    Combine   = {combine_us:>8.1f} μs")
        print(f"    Overlap   = {overlap_pct:>8.1f} %  (dispatch hidden by compute)")
        print(f"    Src free  @ {r['src_inject_us']:>7.1f} μs  "
              f"(NVLink available for next op)")
        print()

    src_freed_us = r_u['src_inject_us'] - r_m['src_inject_us']
    print(f"  → Multicast frees source NVLink {src_freed_us:.1f} μs earlier")
    print(f"  → HBM read savings: "
          f"{r_u['total_hbm_read_MB'] - r_m['total_hbm_read_MB']:.1f} MB "
          f"({(r_u['total_hbm_read_MB'] - r_m['total_hbm_read_MB'])/r_u['total_hbm_read_MB']*100:.0f}%)")
    print("=" * 80)


if __name__ == '__main__':
    main()
