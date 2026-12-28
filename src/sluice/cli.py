"""Command-line interface for `uma-sluice` (`sluice`).

Commands:
  sluice serve   - Run the local Unix-socket UMA admission daemon
  sluice lease   - Run any command under a coordinated unified/GPU memory lease
  sluice status  - Print current budgets, telemetry, and active leases
  sluice watch   - Live terminal dashboard of budgets, pressure, leases & reclaim events
  sluice doctor  - Inspect Apple Silicon RAM, wired limits, socket health, and top processes
  sluice kv      - Estimate exact KV-cache bytes from a Hugging Face config.json
"""

from __future__ import annotations

import argparse
import json
import os
from pathlib import Path
import platform
import signal
import sys
import time
from typing import Any, Sequence

from .adapters.subprocess import run_leased_command
from .calibrate import ProfileRegistry, config_fingerprint, fit_kv_samples
from .client import Broker
from .daemon import SluiceDaemon, __version__, default_socket_path
from .gate import GateConfig, SluiceGateServer
from .kv import MODEL_PRESETS, estimate_kv_from_file, estimate_kv_from_preset
from .privacy import PrivacyMode
from .telemetry import default_telemetry
from .types import BrokerUnavailable, Priority, SluiceError
from .units import format_bytes, parse_bytes


def _bar(used: int, total: int, width: int = 24) -> str:
    if total <= 0:
        return "░" * width
    ratio = min(1.0, max(0.0, used / total))
    filled = int(round(ratio * width))
    return "█" * filled + "░" * (width - filled)


def _parse_duration_s(spec: str) -> float:
    s = spec.strip().lower()
    if s.endswith("ms"):
        return max(0.0, float(s[:-2]) / 1000.0)
    if s.endswith("s"):
        return max(0.0, float(s[:-1]))
    if s.endswith("m"):
        return max(0.0, float(s[:-1]) * 60.0)
    if s.endswith("h"):
        return max(0.0, float(s[:-1]) * 3600.0)
    return max(0.0, float(s))


def _cmd_serve(args: argparse.Namespace) -> int:
    tel = default_telemetry()
    snap = tel.sample()
    mem = snap.memsize_bytes if snap.memsize_bytes > 0 else parse_bytes("16GiB")
    budgets = Budgets_from_args(args, mem, snap.iogpu_wired_limit_bytes)

    daemon = SluiceDaemon(
        socket_path=args.socket,
        telemetry=tel,
        budgets=budgets,
        start_warming=False if args.no_warming else (True if args.warming else None),
    )

    def _handle_sig(signum: int, frame: Any) -> None:
        daemon.stop()

    signal.signal(signal.SIGTERM, _handle_sig)
    signal.signal(signal.SIGINT, _handle_sig)

    print(
        f"uma-sluice {__version__} listening on {daemon.socket_path}\n"
        f"  unified limit : {format_bytes(budgets.unified_limit_bytes)} (guard {format_bytes(budgets.guard_unified_bytes)})\n"
        f"  gpu wired lim : {format_bytes(budgets.gpu_wired_limit_bytes)} (guard {format_bytes(budgets.guard_gpu_bytes)})",
        flush=True,
    )
    daemon.serve_forever()
    return 0


def Budgets_from_args(args: argparse.Namespace, mem: int, iogpu_wired: int) -> Any:
    from .types import Budgets

    uni = parse_bytes(args.unified_limit) if args.unified_limit else None
    gpu = parse_bytes(args.gpu_limit) if args.gpu_limit else None
    g_uni = parse_bytes(args.guard) if args.guard else None
    g_gpu = parse_bytes(args.gpu_guard) if args.gpu_guard else None
    return Budgets.for_machine(
        mem,
        iogpu_wired_limit_bytes=iogpu_wired,
        unified_limit_bytes=uni,
        gpu_wired_limit_bytes=gpu,
        guard_unified_bytes=g_uni,
        guard_gpu_bytes=g_gpu,
    )


def _cmd_lease(args: argparse.Namespace) -> int:
    cmd = list(args.command)
    if cmd and cmd[0] == "--":
        cmd = cmd[1:]
    if not cmd:
        print("sluice lease: missing command after --", file=sys.stderr)
        return 2

    if args.memory:
        unified_bytes = parse_bytes(args.memory)
    elif args.gb is not None:
        unified_bytes = parse_bytes(f"{args.gb}GiB")
    else:
        print("sluice lease: specify --memory (e.g. 24GiB) or --gb", file=sys.stderr)
        return 2

    gpu_bytes = parse_bytes(args.gpu) if args.gpu else unified_bytes
    wait_s = _parse_duration_s(args.wait) if args.wait else 0.0
    return run_leased_command(
        cmd,
        unified_bytes=unified_bytes,
        gpu_bytes=gpu_bytes,
        priority=Priority.parse(args.priority),
        preemptible=args.preemptible,
        killable=args.killable,
        wait_s=wait_s,
        label=args.label or "",
        socket_path=args.socket,
    )


def _format_status_text(st: dict[str, Any]) -> str:
    b = st["budgets"]
    hr = st["headroom"]
    t = st["telemetry"]
    lines = [
        f"SLUICE {st.get('state', 'ready').upper()}  (epoch {st.get('epoch', 1)}, {format_bytes(b['memsize_bytes'])} RAM)",
        f"  Unified   {_bar(hr['effective_unified_bytes'], b['unified_limit_bytes'])}  "
        f"{format_bytes(hr['effective_unified_bytes'])} / {format_bytes(b['unified_limit_bytes'])} "
        f"(avail {format_bytes(hr['unified_available_bytes'])})",
        f"  GPU Wired {_bar(hr['effective_gpu_bytes'], b['gpu_wired_limit_bytes'])}  "
        f"{format_bytes(hr['effective_gpu_bytes'])} / {format_bytes(b['gpu_wired_limit_bytes'])} "
        f"(avail {format_bytes(hr['gpu_available_bytes'])})",
        f"  Pressure  {str(t.get('pressure', 'unknown')).upper():<10}  "
        f"Thermal: {str(t.get('thermal', 'unknown')).upper():<8}  "
        f"Swap: {format_bytes(int(t.get('swap_used_bytes', 0)))}  "
        f"Active: {st.get('active_lease_count', 0)}  Queued: {st.get('queued_waiters', 0)}",
    ]
    leases = st.get("leases") or []
    if leases:
        lines.append("")
        lines.append(f"  {'CLIENT':<18} {'PRIO':<12} {'UNIFIED':>10} {'GPU LIM':>10} {'PID':>7}  {'FLAGS'}")
        for l in leases:
            flags = []
            if l.get("preemptible"):
                flags.append("preemptible")
            if l.get("killable"):
                flags.append("killable")
            if l.get("disconnected"):
                flags.append("reconciling")
            lines.append(
                f"  {str(l.get('label', l.get('client', '')))[:18]:<18} "
                f"{str(l.get('priority', '')):<12} "
                f"{format_bytes(int(l['unified_bytes'])):>10} "
                f"{format_bytes(int(l['current_gpu_limit_bytes'])):>10} "
                f"{int(l['pid']):>7}  {','.join(flags)}"
            )
    events = st.get("recent_events") or []
    if events:
        lines.append("")
        lines.append("  Recent events:")
        for ev in events[-5:]:
            kind = ev.get("kind", "")
            client = ev.get("client", ev.get("lease_id", ""))
            extra = f" level={ev['level']}" if "level" in ev else ""
            lines.append(f"    - {kind}: {client}{extra}")
    return "\n".join(lines)


def _cmd_status(args: argparse.Namespace) -> int:
    try:
        with Broker.connect(socket_path=args.socket, client_name="sluice-cli", runtime="cli", caps=()) as b:
            st = b.status(include_leases=True)
    except BrokerUnavailable as exc:
        print(f"sluice: {exc.message}", file=sys.stderr)
        return 1
    if args.json:
        print(json.dumps(st, indent=2))
    else:
        print(_format_status_text(st))
    return 0


def _cmd_watch(args: argparse.Namespace) -> int:
    interval = max(0.2, float(args.interval))
    try:
        with Broker.connect(socket_path=args.socket, client_name="sluice-watch", runtime="cli", caps=()) as b:
            while True:
                st = b.status(include_leases=True)
                sys.stdout.write("\033[2J\033[H")
                sys.stdout.write(_format_status_text(st) + "\n")
                sys.stdout.flush()
                time.sleep(interval)
    except KeyboardInterrupt:
        return 0
    except SluiceError as exc:
        print(f"sluice watch: {exc.message}", file=sys.stderr)
        return 1


def _cmd_doctor(args: argparse.Namespace) -> int:
    from .types import Budgets

    tel = default_telemetry()
    snap = tel.sample()
    sock = Path(args.socket) if args.socket else default_socket_path()
    chip = getattr(tel, "chip_brand", "") or platform.processor() or platform.machine()
    default_budgets = (
        Budgets.for_machine(snap.memsize_bytes, iogpu_wired_limit_bytes=snap.iogpu_wired_limit_bytes).to_dict()
        if snap.memsize_bytes > 0
        else None
    )
    report: dict[str, Any] = {
        "version": __version__,
        "chip": chip,
        "platform": platform.platform(),
        "machine": platform.machine(),
        "python": platform.python_version(),
        "socket_path": str(sock),
        "socket_path_bytes": len(str(sock).encode("utf-8")),
        "socket_path_ok": len(str(sock).encode("utf-8")) <= 103,
        "socket_exists": sock.exists(),
        "default_budgets": default_budgets,
        "telemetry": snap.to_dict(),
        "top_processes": tel.list_top_processes(limit=8),
    }
    try:
        with Broker.connect(socket_path=sock, client_name="sluice-doctor", runtime="cli", caps=(), timeout=1.5) as b:
            report["daemon_reachable"] = True
            report["daemon_state"] = b.status(include_leases=False).get("state")
    except SluiceError:
        report["daemon_reachable"] = False

    if args.json:
        print(json.dumps(report, indent=2))
        return 0

    print(f"uma-sluice doctor ({__version__})")
    print(f"  Chip         : {chip} ({report['machine']} · {report['platform']})")
    print(f"  RAM          : {format_bytes(snap.memsize_bytes)} (used {format_bytes(snap.used_unified_bytes)}, wired {format_bytes(snap.wired_bytes)})")
    print(f"  Pressure     : {snap.pressure.label.upper()} (thermal={snap.thermal.label.upper()}, level_pct={snap.memorystatus_level_pct}, swap={format_bytes(snap.swap_used_bytes)})")
    wired_note = format_bytes(snap.iogpu_wired_limit_bytes) if snap.iogpu_wired_limit_bytes > 0 else "system default (~75%)"
    print(f"  IOGPU wired  : {wired_note}")
    if default_budgets is not None:
        print(
            f"  Default caps : unified {format_bytes(default_budgets['unified_limit_bytes'])} "
            f"(guard {format_bytes(default_budgets['guard_unified_bytes'])}), "
            f"gpu wired {format_bytes(default_budgets['gpu_wired_limit_bytes'])} "
            f"(guard {format_bytes(default_budgets['guard_gpu_bytes'])})"
        )
    print(f"  Socket path  : {sock} ({report['socket_path_bytes']}/103 bytes, ok={report['socket_path_ok']})")
    print(f"  Daemon live  : {report['daemon_reachable']}")
    if report["top_processes"]:
        print("  Top same-UID memory consumers:")
        for p in report["top_processes"][:6]:
            print(f"    - pid {p['pid']:<6} {str(p['name']):<24} {format_bytes(int(p['phys_footprint_bytes']))}")
    return 0


def _cmd_kv(args: argparse.Namespace) -> int:
    if args.list_presets:
        if args.json:
            print(json.dumps(sorted(MODEL_PRESETS.keys()), indent=2))
        else:
            print("Available built-in KV presets (`sluice kv --preset <name>`):")
            for name in sorted(MODEL_PRESETS):
                cfg = MODEL_PRESETS[name]
                print(f"  - {name:<18} ({cfg.get('model_type', 'transformer')}, {cfg.get('num_hidden_layers')} layers)")
        return 0

    if args.preset:
        try:
            est = estimate_kv_from_preset(
                args.preset,
                tokens=args.tokens,
                sequences=args.sequences,
                kv_dtype=args.dtype,
                mla_mode=args.mla_mode,
            )
        except ValueError as exc:
            print(f"sluice kv: {exc}", file=sys.stderr)
            return 2
    elif args.config:
        est = estimate_kv_from_file(
            args.config,
            tokens=args.tokens,
            sequences=args.sequences,
            kv_dtype=args.dtype,
            mla_mode=args.mla_mode,
        )
    else:
        print("sluice kv: provide a config.json path or --preset <name> (use --list-presets to see options)", file=sys.stderr)
        return 2
    if args.json:
        print(json.dumps(est.to_dict(), indent=2))
    else:
        print(f"KV Cache Estimate ({est.provenance})")
        print(f"  Total (with margin) : {format_bytes(est.total_bytes)} ({est.total_bytes:,} bytes)")
        print(f"  Steady bytes/token  : {est.bytes_per_token_steady:,.1f} B/tok")
        if est.attention_bytes:
            print(f"  Attention tensors   : {format_bytes(est.attention_bytes)}")
        if est.mla_bytes:
            print(f"  MLA cache           : {format_bytes(est.mla_bytes)}")
        if est.recurrent_bytes:
            print(f"  Recurrent/SSM state : {format_bytes(est.recurrent_bytes)}")
        for n in est.notes:
            print(f"  Note: {n}")
    return 0


def _cmd_force_release(args: argparse.Namespace) -> int:
    try:
        with Broker.connect(socket_path=args.socket, client_name="sluice-cli", runtime="cli", caps=()) as b:
            res = b.force_release(args.lease_id)
    except SluiceError as exc:
        print(f"sluice release: {exc.message}", file=sys.stderr)
        return 1
    print(json.dumps(res, indent=2))
    return 0


def _cmd_gate(args: argparse.Namespace) -> int:
    host, _, port_s = args.listen.rpartition(":")
    listen_host = (host or "127.0.0.1").strip("[]")
    listen_port = int(port_s) if port_s else 8081
    principal_tokens: dict[str, str] = {}
    for entry in (args.principal_token or []):
        pname, sep, tok = entry.partition("=")
        if not sep or not pname.strip() or not tok.strip():
            print(f"invalid --principal-token {entry!r}; expected PRINCIPAL=TOKEN", file=sys.stderr)
            return 2
        principal_tokens[tok.strip()] = pname.strip()

    cal_profile = None
    if args.calibrated_profile:
        reg = ProfileRegistry(args.registry)
        cal_profile = reg.get(args.calibrated_profile)
        if cal_profile is None:
            print(f"calibrated profile not found in {reg.path}: {args.calibrated_profile}", file=sys.stderr)
            return 2

    cfg = GateConfig(
        upstream_url=args.upstream,
        listen_host=listen_host,
        listen_port=listen_port,
        socket_path=args.socket,
        request_memory_bytes=parse_bytes(args.request_memory),
        request_gpu_bytes=parse_bytes(args.request_gpu) if args.request_gpu else None,
        priority=Priority.parse(args.priority),
        wait_s=_parse_duration_s(args.wait),
        upstream_timeout_s=_parse_duration_s(args.upstream_timeout),
        request_deadline_s=_parse_duration_s(args.request_deadline) if args.request_deadline else None,
        cancel_on_client_eof=not args.no_cancel_on_client_eof,
        model_config_path=args.model_config,
        kv_dtype=args.kv_dtype,
        calibrated_profile=cal_profile,
        privacy_mode=PrivacyMode(args.privacy),
        backend_kind=args.backend,
        template_verified=args.template_verified,
        principal_tokens=principal_tokens,
        allow_non_loopback=args.allow_non_loopback,
    )
    server = SluiceGateServer(cfg)

    def _sig(signum: int, frame: Any) -> None:
        server.stop()

    signal.signal(signal.SIGTERM, _sig)
    signal.signal(signal.SIGINT, _sig)
    print(
        f"uma-sluice gate {__version__} listening on http://{listen_host}:{listen_port} -> {args.upstream}\n"
        f"  request envelope : {format_bytes(cfg.request_memory_bytes)} (priority={cfg.priority.label}, wait={cfg.wait_s}s, privacy={cfg.privacy_mode.value})",
        flush=True,
    )
    server.serve_forever()
    return 0


def _cmd_calibrate(args: argparse.Namespace) -> int:
    samples: list[tuple[int, int]] = []
    for item in args.samples.split(","):
        item = item.strip()
        if not item:
            continue
        tok_s, _, mem_s = item.partition(":")
        if not mem_s:
            print(f"invalid sample {item!r}; expected TOKENS:SIZE (e.g. 8192:1.2GiB)", file=sys.stderr)
            return 2
        samples.append((int(tok_s), parse_bytes(mem_s)))
    sha = config_fingerprint(args.config)
    prof = fit_kv_samples(
        samples,
        config_sha256=sha,
        runtime=args.runtime,
        runtime_version=args.runtime_version,
        kv_dtype=args.dtype,
    )
    if args.save:
        reg = ProfileRegistry(args.registry)
        reg.save(prof)
    if args.json:
        print(json.dumps(prof.to_dict(), indent=2))
    else:
        print(f"Calibrated KV Profile: {prof.profile_key}")
        print(f"  Base overhead : {format_bytes(prof.base_overhead_bytes)}")
        print(f"  Slope         : {prof.bytes_per_token:,.1f} B/token (R^2={prof.r_squared})")
        print(f"  O(T^2) warn   : {prof.quadratic_warning}")
        print(f"  32K prediction: {format_bytes(prof.predict_bytes(32768))}")
    return 0


def build_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(prog="sluice", description="Apple Silicon cross-process UMA broker & GPU wired-budget splitter.")
    p.add_argument("--socket", default=None, help="Override Unix socket path (or set SLUICE_SOCKET)")
    sub = p.add_subparsers(dest="cmd", required=True)

    ps = sub.add_parser("serve", help="Run the Sluice daemon")
    ps.add_argument("--unified-limit", default=None, help="Unified memory ceiling (e.g. 96GiB)")
    ps.add_argument("--gpu-limit", default=None, help="GPU wired memory ceiling (e.g. 72GiB)")
    ps.add_argument("--guard", default=None, help="Unified safety guard band (e.g. 4GiB)")
    ps.add_argument("--gpu-guard", default=None, help="GPU wired safety guard band (e.g. 2GiB)")
    ps.add_argument("--warming", action="store_true", help="Force 10s warming window on startup")
    ps.add_argument("--no-warming", action="store_true", help="Disable auto-warming on restart")
    ps.set_defaults(func=_cmd_serve)

    pl = sub.add_parser("lease", help="Run a command under a coordinated Sluice lease")
    pl.add_argument("--memory", default=None, help="Unified memory peak (e.g. 24GiB, 16GB)")
    pl.add_argument("--gb", type=float, default=None, help="Unified memory peak in GiB")
    pl.add_argument("--gpu", default=None, help="GPU wired memory peak (defaults to --memory)")
    pl.add_argument("--priority", default="standard", help="interactive|standard|batch|background")
    pl.add_argument("--wait", default="0s", help="Max queue wait duration (e.g. 30s, 500ms)")
    pl.add_argument("--preemptible", action="store_true", default=None, help="Mark lease preemptible")
    pl.add_argument("--killable", action="store_true", help="Allow graceful SIGTERM->SIGKILL on evict")
    pl.add_argument("--label", default=None, help="Human label shown in watch/status")
    pl.add_argument("command", nargs=argparse.REMAINDER, help="Command to run after --")
    pl.set_defaults(func=_cmd_lease)

    pst = sub.add_parser("status", help="Show current broker status")
    pst.add_argument("--json", action="store_true", help="Output raw JSON")
    pst.set_defaults(func=_cmd_status)

    pw = sub.add_parser("watch", help="Live terminal dashboard")
    pw.add_argument("--interval", type=float, default=0.5, help="Refresh interval in seconds")
    pw.set_defaults(func=_cmd_watch)

    pd = sub.add_parser("doctor", help="Diagnose Apple Silicon memory, wired limits & daemon health")
    pd.add_argument("--json", action="store_true", help="Output raw JSON")
    pd.set_defaults(func=_cmd_doctor)

    pr = sub.add_parser("release", help="Operator force-release of a stale or disconnected lease")
    pr.add_argument("lease_id", help="Lease ID (e.g. L_...)")
    pr.set_defaults(func=_cmd_force_release)

    pk = sub.add_parser("kv", help="Estimate KV-cache bytes from a model config.json or built-in preset")
    pk.add_argument("config", nargs="?", default=None, help="Path to Hugging Face config.json")
    pk.add_argument("--preset", default=None, help="Built-in model preset (e.g. qwen2.5-32b, llama-3.3-70b, gemma-3-27b)")
    pk.add_argument("--list-presets", action="store_true", help="List available built-in model presets")
    pk.add_argument("--tokens", type=int, default=32768, help="Prompt + max_tokens length")
    pk.add_argument("--sequences", type=int, default=1, help="Concurrent sequences")
    pk.add_argument("--dtype", default="bf16", help="bf16|fp16|fp8|q8|q4")
    pk.add_argument("--mla-mode", default="decompressed", choices=("compressed", "decompressed"))
    pk.add_argument("--json", action="store_true")
    pk.set_defaults(func=_cmd_kv)

    pg = sub.add_parser("gate", help="Run OpenAI/Anthropic reverse-proxy gate returning 503 Retry-After under budget pressure")
    pg.add_argument("--upstream", required=True, help="Upstream server URL (e.g. http://127.0.0.1:8080)")
    pg.add_argument("--listen", default="127.0.0.1:8081", help="Local bind host:port")
    pg.add_argument("--allow-non-loopback", action="store_true", help="Explicitly allow binding gate outside loopback")
    pg.add_argument("--request-memory", default="4GiB", help="Base unified memory reservation per request")
    pg.add_argument("--request-gpu", default=None, help="Base GPU wired reservation per request")
    pg.add_argument("--priority", default="interactive", help="interactive|standard|batch|background")
    pg.add_argument("--wait", default="10s", help="Max queue wait before returning 503 Retry-After")
    pg.add_argument("--upstream-timeout", default="300s", help="Per-read upstream inactivity timeout (e.g. 300s)")
    pg.add_argument("--request-deadline", default=None, help="Optional absolute end-to-end upstream request deadline (e.g. 600s)")
    pg.add_argument("--no-cancel-on-client-eof", action="store_true", help="Allow TCP half-closed (SHUT_WR) clients instead of cancelling on receive-side EOF")
    pg.add_argument("--model-config", default=None, help="Optional config.json for token-aware KV pricing")
    pg.add_argument("--kv-dtype", default="bf16", help="KV dtype for config.json pricing")
    pg.add_argument("--calibrated-profile", default=None, help="Profile key from sluice calibrate registry")
    pg.add_argument("--registry", default=None, help="Optional custom calibrated profile registry JSON path")
    pg.add_argument("--privacy", default="shared", choices=("shared", "principal", "stateless"))
    pg.add_argument("--principal-token", action="append", default=[], help="Authenticated principal mapping PRINCIPAL=TOKEN (repeatable)")
    pg.add_argument("--backend", default="mlx_lm", choices=("vllm", "omlx", "llamacpp", "mlx_lm", "ollama"))
    pg.add_argument("--template-verified", action="store_true", help="Assert chat template passed verify_template_nonce_position()")
    pg.set_defaults(func=_cmd_gate)

    pc = sub.add_parser("calibrate", help="Fit and save an empirical KV-cache memory profile from measured samples")
    pc.add_argument("--config", required=True, help="Path to Hugging Face config.json")
    pc.add_argument("--runtime", default="mlx", help="Runtime identifier (mlx|omlx|vllm|llamacpp)")
    pc.add_argument("--runtime-version", default="0.0", help="Runtime version string")
    pc.add_argument("--dtype", default="bf16", help="KV cache dtype")
    pc.add_argument("--samples", required=True, help="Comma-separated TOKENS:SIZE pairs (e.g. 1024:256MiB,8192:1.2GiB,32768:4.2GiB)")
    pc.add_argument("--save", action="store_true", help="Save calibrated profile to registry")
    pc.add_argument("--registry", default=None, help="Optional custom profile registry JSON path")
    pc.add_argument("--json", action="store_true")
    pc.set_defaults(func=_cmd_calibrate)

    return p


def main(argv: Sequence[str] | None = None) -> int:
    parser = build_parser()
    args = parser.parse_args(argv)
    return int(args.func(args))


if __name__ == "__main__":
    raise SystemExit(main())
