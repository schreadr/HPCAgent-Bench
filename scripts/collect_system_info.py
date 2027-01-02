#!/usr/bin/env python3
"""Collect comprehensive hardware, OS, compiler, GPU, Slurm, Git, and Python environment
metadata for an HPC Artifact Description / Artifact Evaluation (AD/AE) appendix.

Outputs both a human-readable Markdown report (`--out-md`) and a structured JSON file
(`--out-json`). Uses only the Python standard library so it works in any environment.
"""

from __future__ import annotations

import argparse
import datetime
import json
import os
import pathlib
import platform
import re
import resource
import shutil
import socket
import subprocess
import sys
from typing import Any


def _run(cmd: list[str], timeout: float = 10.0) -> str | None:
    try:
        proc = subprocess.run(
            cmd,
            stdout=subprocess.PIPE,
            stderr=subprocess.STDOUT,
            text=True,
            timeout=timeout,
            check=False,
        )
        out = (proc.stdout or "").strip()
        return out if proc.returncode == 0 and out else None
    except Exception:
        return None


def _run_shell(cmd: str, timeout: float = 10.0) -> str | None:
    try:
        proc = subprocess.run(
            ["bash", "-lc", cmd],
            stdout=subprocess.PIPE,
            stderr=subprocess.STDOUT,
            text=True,
            timeout=timeout,
            check=False,
        )
        out = (proc.stdout or "").strip()
        return out if out else None
    except Exception:
        return None


def _read_text(path: str) -> str | None:
    try:
        return pathlib.Path(path).read_text(encoding="utf-8", errors="replace").strip()
    except Exception:
        return None


def _parse_os_release() -> dict[str, str]:
    raw = _read_text("/etc/os-release")
    if not raw:
        return {}
    out: dict[str, str] = {}
    for line in raw.splitlines():
        if "=" in line and not line.startswith("#"):
            k, v = line.split("=", 1)
            out[k.strip()] = v.strip().strip('"')
    return out


def _collect_cpu() -> dict[str, Any]:
    info: dict[str, Any] = {
        "architecture": platform.machine(),
        "logical_cpus_total": os.cpu_count(),
    }
    try:
        aff = sorted(os.sched_getaffinity(0))
        info["affinity_cpu_count"] = len(aff)
        info["affinity_cpus"] = aff
    except Exception:
        pass

    lscpu_raw = _run(["lscpu"])
    if lscpu_raw:
        parsed: dict[str, str] = {}
        for line in lscpu_raw.splitlines():
            if ":" in line:
                k, v = line.split(":", 1)
                parsed[k.strip()] = v.strip()
        info["lscpu"] = parsed
        for src_key, dst_key in (
            ("Model name", "model_name"),
            ("Vendor ID", "vendor_id"),
            ("Socket(s)", "sockets"),
            ("Core(s) per socket", "cores_per_socket"),
            ("Thread(s) per core", "threads_per_core"),
            ("NUMA node(s)", "numa_nodes"),
            ("CPU max MHz", "cpu_max_mhz"),
            ("CPU min MHz", "cpu_min_mhz"),
            ("L1d cache", "l1d_cache"),
            ("L1i cache", "l1i_cache"),
            ("L2 cache", "l2_cache"),
            ("L3 cache", "l3_cache"),
        ):
            if src_key in parsed:
                info[dst_key] = parsed[src_key]
        if "Flags" in parsed:
            flags = parsed["Flags"].split()
            interesting = [
                f
                for f in (
                    "sse4_2",
                    "avx",
                    "avx2",
                    "fma",
                    "f16c",
                    "avx512f",
                    "avx512dq",
                    "avx512bw",
                    "avx512vl",
                    "avx512_bf16",
                    "amx_tile",
                    "asimd",
                    "sve",
                    "sve2",
                )
                if f in flags
            ]
            info["isa_extensions"] = interesting

    if "model_name" not in info:
        cpuinfo = _read_text("/proc/cpuinfo") or ""
        m = re.search(r"^model name\s*:\s*(.+)$", cpuinfo, re.MULTILINE)
        if m:
            info["model_name"] = m.group(1).strip()

    gov = _read_text("/sys/devices/system/cpu/cpu0/cpufreq/scaling_governor")
    if gov:
        info["cpufreq_governor"] = gov
    boost = _read_text("/sys/devices/system/cpu/cpufreq/boost")
    if boost is not None:
        info["cpufreq_boost"] = boost

    numa_show = _run(["numactl", "--show"])
    if numa_show:
        info["numactl_show"] = numa_show

    return info


def _collect_memory() -> dict[str, Any]:
    info: dict[str, Any] = {}
    meminfo = _read_text("/proc/meminfo") or ""
    for key in ("MemTotal", "MemAvailable", "SwapTotal", "HugePages_Total", "Hugepagesize"):
        m = re.search(rf"^{key}:\s*(.+)$", meminfo, re.MULTILINE)
        if m:
            info[key] = m.group(1).strip()
    if "MemTotal" in info:
        m_kb = re.match(r"(\d+)\s*kB", info["MemTotal"])
        if m_kb:
            info["mem_total_gib"] = round(int(m_kb.group(1)) / (1024 * 1024), 2)
    return info


def _collect_gpu() -> dict[str, Any]:
    info: dict[str, Any] = {"available": False}
    if shutil.which("nvidia-smi"):
        fields = [
            "index",
            "name",
            "uuid",
            "pci.bus_id",
            "driver_version",
            "vbios_version",
            "compute_cap",
            "memory.total",
            "power.limit",
            "power.default_limit",
            "clocks.max.sm",
            "clocks.max.mem",
            "clocks.current.sm",
            "clocks.current.mem",
            "persistence_mode",
            "ecc.mode.current",
            "pcie.link.gen.max",
            "pcie.link.gen.current",
            "pcie.link.width.max",
            "pcie.link.width.current",
        ]
        raw = _run(
            [
                "nvidia-smi",
                f"--query-gpu={','.join(fields)}",
                "--format=csv,noheader",
            ]
        )
        if not raw:
            # Fallback to core universally-supported fields if driver rejects an extended query column
            fields = [
                "index",
                "name",
                "uuid",
                "driver_version",
                "vbios_version",
                "compute_cap",
                "memory.total",
                "power.limit",
                "clocks.max.sm",
                "clocks.max.mem",
            ]
            raw = _run(
                [
                    "nvidia-smi",
                    f"--query-gpu={','.join(fields)}",
                    "--format=csv,noheader",
                ]
            )
        if raw:
            gpus = []
            for line in raw.splitlines():
                vals = [v.strip() for v in line.split(",")]
                if len(vals) == len(fields):
                    gpus.append(dict(zip(fields, vals)))
            if gpus:
                info["available"] = True
                info["nvidia_smi_gpus"] = gpus
                info["driver_version"] = gpus[0].get("driver_version")
        smi_header = _run(["nvidia-smi"])
        if smi_header:
            m = re.search(r"CUDA Version:\s*([0-9.]+)", smi_header)
            if m:
                info["driver_cuda_version"] = m.group(1)

    # Best-effort PyTorch CUDA device properties (works when run under project venv)
    try:
        import torch  # type: ignore

        info["torch_cuda_version"] = getattr(torch.version, "cuda", None)
        info["torch_cudnn_version"] = (
            torch.backends.cudnn.version() if torch.backends.cudnn.is_available() else None
        )
        if torch.cuda.is_available():
            info["available"] = True
            props_list = []
            for i in range(torch.cuda.device_count()):
                p = torch.cuda.get_device_properties(i)
                props_list.append(
                    {
                        "index": i,
                        "name": p.name,
                        "compute_capability": f"{p.major}.{p.minor}",
                        "total_memory_mib": round(p.total_memory / (1024 * 1024), 1),
                        "multi_processor_count": p.multi_processor_count,
                        "warp_size": getattr(p, "warp_size", None),
                        "l2_cache_size_bytes": getattr(p, "L2_cache_size", None),
                        "max_threads_per_multi_processor": getattr(
                            p, "max_threads_per_multi_processor", None
                        ),
                        "regs_per_multiprocessor": getattr(p, "regs_per_multiprocessor", None),
                        "shared_mem_per_multiprocessor_bytes": getattr(
                            p, "shared_memory_per_multiprocessor", None
                        ),
                        "shared_mem_per_block_bytes": getattr(p, "shared_memory_per_block", None),
                    }
                )
            info["torch_cuda_devices"] = props_list
    except Exception:
        pass

    return info


def _collect_compilers_and_tools() -> dict[str, Any]:
    tools: dict[str, Any] = {}
    for name, cmd in (
        ("gcc", ["gcc", "--version"]),
        ("g++", ["g++", "--version"]),
        ("clang", ["clang", "--version"]),
        ("nvcc", ["nvcc", "--version"]),
        ("ncu", ["ncu", "--version"]),
        ("nsys", ["nsys", "--version"]),
        ("uv", ["uv", "--version"]),
        ("ldd_glibc", ["ldd", "--version"]),
    ):
        if shutil.which(cmd[0]):
            out = _run(cmd)
            if out:
                lines = [ln.strip() for ln in out.splitlines() if ln.strip()]
                tools[name] = " | ".join(lines[:4]) if name == "nvcc" else lines[0]

    loaded_mods = os.environ.get("LOADEDMODULES")
    if loaded_mods:
        tools["loaded_modules"] = loaded_mods.split(":")

    return tools


def _collect_python_packages() -> dict[str, Any]:
    info: dict[str, Any] = {
        "executable": sys.executable,
        "version": sys.version.replace("\n", " "),
        "implementation": platform.python_implementation(),
    }
    key_pkgs = [
        "hpcagent-bench",
        "torch",
        "triton",
        "numba",
        "llvmlite",
        "numpy",
        "scipy",
        "pandas",
        "matplotlib",
        "cupy-cuda12x",
        "cupy-cuda13x",
        "cupy",
        "pylibcugraph",
        "pylibcugraph-cu12",
        "pylibcugraph-cu13",
        "cuda-python",
        "dace",
        "jax",
        "nvidia-cublas-cu12",
        "nvidia-cublas-cu13",
        "nvidia-cusparse-cu12",
        "nvidia-cusparse-cu13",
        "nvidia-cusolver-cu12",
        "nvidia-cusolver-cu13",
        "nvidia-cuda-runtime-cu12",
        "nvidia-cuda-runtime-cu13",
        "nvidia-nccl-cu12",
        "nvidia-nccl-cu13",
    ]
    versions: dict[str, str] = {}
    all_installed: dict[str, str] = {}
    try:
        from importlib import metadata

        for dist in metadata.distributions():
            name = (dist.metadata.get("Name") or "").strip()
            if name:
                all_installed[name] = dist.version
        lower_map = {k.lower(): (k, v) for k, v in all_installed.items()}
        for pkg in key_pkgs:
            hit = lower_map.get(pkg.lower())
            if hit:
                versions[hit[0]] = hit[1]
        # Also include any installed nvidia-* or *cugraph*/*cupy* packages
        for k_low, (k_orig, ver) in sorted(lower_map.items()):
            if k_low.startswith(("nvidia-", "cuda-", "cugraph", "pylibcugraph", "rmm", "rapids")):
                versions.setdefault(k_orig, ver)
    except Exception:
        pass

    info["key_packages"] = versions
    try:
        import hpcagent_bench  # type: ignore

        info["hpcagent_bench_source"] = str(pathlib.Path(hpcagent_bench.__file__).resolve())
    except Exception:
        pass
    info["installed_package_count"] = len(all_installed)
    info["all_packages"] = dict(sorted(all_installed.items(), key=lambda kv: kv[0].lower()))
    return info


def _collect_slurm() -> dict[str, str]:
    return {k: v for k, v in sorted(os.environ.items()) if k.startswith(("SLURM_", "SLURMD_"))}


def _collect_env_vars() -> dict[str, str]:
    prefixes = (
        "OMP_",
        "MKL_",
        "OPENBLAS_",
        "NUMBA_",
        "TRITON_",
        "CUDA_",
        "NVIDIA_",
        "HPCAGENT_BENCH_",
        "UV_PROJECT_ENVIRONMENT",
        "PYTHONHASHSEED",
        "CC",
        "CXX",
    )
    out: dict[str, str] = {}
    for k, v in sorted(os.environ.items()):
        if k in ("CC", "CXX", "PYTHONHASHSEED", "UV_PROJECT_ENVIRONMENT") or k.startswith(prefixes[:9]):
            out[k] = v
    try:
        soft, hard = resource.getrlimit(resource.RLIMIT_STACK)
        fmt = lambda v: "unlimited" if v == resource.RLIM_INFINITY else f"{v // 1024} KiB"
        out["ulimit_stack"] = f"soft={fmt(soft)}, hard={fmt(hard)}"
    except Exception:
        pass
    return out


def _collect_git(repo_dir: pathlib.Path | None) -> dict[str, Any]:
    if repo_dir is None or not (repo_dir / ".git").exists():
        return {"available": False}
    cwd = str(repo_dir)

    def _git(*args: str) -> str | None:
        return _run(["git", "-C", cwd, *args])

    branch = _git("rev-parse", "--abbrev-ref", "HEAD")
    commit = _git("rev-parse", "HEAD")
    commit_date = _git("show", "-s", "--format=%cI", "HEAD")
    commit_subject = _git("show", "-s", "--format=%s", "HEAD")
    remote = _git("config", "--get", "remote.origin.url")
    status = _git("status", "--porcelain")
    dirty_lines = status.splitlines() if status else []
    return {
        "available": True,
        "repo_root": cwd,
        "remote_origin": remote,
        "branch": branch,
        "commit": commit,
        "commit_date": commit_date,
        "commit_subject": commit_subject,
        "dirty": len(dirty_lines) > 0,
        "dirty_count": len(dirty_lines),
        "dirty_paths": dirty_lines[:50],
    }


def _render_markdown(data: dict[str, Any]) -> str:
    lines: list[str] = []
    role = data.get("role", "Evaluation")
    lines.append(f"# System & Environment Information — {role} (Artifact Appendix Source)")
    lines.append("")
    lines.append("## 1. Execution & Provenance")
    lines.append(f"- **Timestamp (Local / UTC):** `{data['timestamp_local']}` / `{data['timestamp_utc']}`")
    lines.append(f"- **Host / FQDN:** `{data['hostname']}`")
    if data.get("command"):
        lines.append(f"- **Command:** `{data['command']}`")
    if data.get("run_config"):
        lines.append("- **Run Configuration:**")
        for k, v in data["run_config"].items():
            lines.append(f"  - `{k}`: `{v}`")

    git = data.get("git", {})
    if git.get("available"):
        lines.append(f"- **Git Repository:** `{git.get('remote_origin') or git.get('repo_root')}`")
        lines.append(f"- **Git Branch / Commit:** `{git.get('branch')}` @ `{git.get('commit')}`")
        lines.append(f"- **Commit Date / Subject:** `{git.get('commit_date')}` — {git.get('commit_subject')}")
        lines.append(f"- **Working Tree Dirty:** `{git.get('dirty')}` ({git.get('dirty_count', 0)} path(s))")

    slurm = data.get("slurm", {})
    if slurm:
        lines.append("")
        lines.append("## 2. Slurm Allocation")
        for k in (
            "SLURM_JOB_ID",
            "SLURM_JOB_NAME",
            "SLURM_JOB_PARTITION",
            "SLURM_JOB_ACCOUNT",
            "SLURM_JOB_QOS",
            "SLURM_NODELIST",
            "SLURMD_NODENAME",
            "SLURM_NTASKS",
            "SLURM_CPUS_PER_TASK",
            "SLURM_MEM_PER_CPU",
            "SLURM_MEM_PER_NODE",
            "SLURM_GPUS",
            "SLURM_JOB_GPUS",
            "SLURM_GRES",
        ):
            if k in slurm:
                lines.append(f"- `{k}`: `{slurm[k]}`")

    cpu = data.get("cpu", {})
    mem = data.get("memory", {})
    lines.append("")
    lines.append("## 3. CPU & Host Memory")
    lines.append(f"- **Architecture:** `{cpu.get('architecture', 'unknown')}`")
    lines.append(f"- **CPU Model:** `{cpu.get('model_name', 'unknown')}`")
    lines.append(
        f"- **Topology:** sockets=`{cpu.get('sockets', '?')}`, "
        f"cores/socket=`{cpu.get('cores_per_socket', '?')}`, "
        f"threads/core=`{cpu.get('threads_per_core', '?')}`, "
        f"total logical CPUs=`{cpu.get('logical_cpus_total', '?')}`, "
        f"NUMA nodes=`{cpu.get('numa_nodes', '?')}`"
    )
    if "affinity_cpu_count" in cpu:
        aff = cpu["affinity_cpus"]
        aff_preview = f"{aff[:12]}..." if len(aff) > 12 else str(aff)
        lines.append(f"- **Process CPU Affinity:** `{cpu['affinity_cpu_count']}` core(s) (`{aff_preview}`)")
    if any(k in cpu for k in ("l1d_cache", "l1i_cache", "l2_cache", "l3_cache")):
        lines.append(
            f"- **Caches:** L1d=`{cpu.get('l1d_cache', '?')}`, L1i=`{cpu.get('l1i_cache', '?')}`, "
            f"L2=`{cpu.get('l2_cache', '?')}`, L3=`{cpu.get('l3_cache', '?')}`"
        )
    if cpu.get("cpu_min_mhz") or cpu.get("cpu_max_mhz") or cpu.get("cpufreq_governor"):
        lines.append(
            f"- **Frequency / Governor:** min=`{cpu.get('cpu_min_mhz', '?')}` MHz, "
            f"max=`{cpu.get('cpu_max_mhz', '?')}` MHz, governor=`{cpu.get('cpufreq_governor', '?')}`, "
            f"boost=`{cpu.get('cpufreq_boost', '?')}`"
        )
    if cpu.get("isa_extensions"):
        lines.append(f"- **SIMD / ISA Extensions:** `{', '.join(cpu['isa_extensions'])}`")
    if mem:
        lines.append(
            f"- **Host RAM:** `{mem.get('mem_total_gib', '?')} GiB` "
            f"(`MemTotal={mem.get('MemTotal', '?')}`, `MemAvailable={mem.get('MemAvailable', '?')}`)"
        )

    gpu = data.get("gpu", {})
    lines.append("")
    lines.append("## 4. GPU Hardware & Driver")
    if not gpu.get("available"):
        lines.append("- None detected (CPU-only node).")
    else:
        lines.append(
            f"- **NVIDIA Driver / Driver CUDA:** `{gpu.get('driver_version', '?')}` / "
            f"`CUDA {gpu.get('driver_cuda_version', '?')}`"
        )
        if gpu.get("torch_cuda_version"):
            lines.append(
                f"- **PyTorch CUDA / cuDNN:** `CUDA {gpu.get('torch_cuda_version')}` / "
                f"`cuDNN {gpu.get('torch_cudnn_version', '?')}`"
            )
        for g in gpu.get("nvidia_smi_gpus", []):
            lines.append(
                f"- **GPU {g.get('index', '0')}:** `{g.get('name')}` (CC `{g.get('compute_cap')}`, "
                f"VRAM `{g.get('memory.total')}`, VBIOS `{g.get('vbios_version')}`, "
                f"max SM/Mem clocks `{g.get('clocks.max.sm')}` / `{g.get('clocks.max.mem')}`, "
                f"power limit `{g.get('power.limit')}`, ECC `{g.get('ecc.mode.current')}`, "
                f"PCIe Gen `{g.get('pcie.link.gen.current')}`/`{g.get('pcie.link.gen.max')}` "
                f"x`{g.get('pcie.link.width.current')}`)"
            )
        for p in gpu.get("torch_cuda_devices", []):
            l2_mb = (
                f"{p['l2_cache_size_bytes'] / (1024 * 1024):.1f} MiB"
                if p.get("l2_cache_size_bytes")
                else "?"
            )
            smem_kb = (
                f"{p['shared_mem_per_multiprocessor_bytes'] / 1024:.0f} KiB"
                if p.get("shared_mem_per_multiprocessor_bytes")
                else "?"
            )
            lines.append(
                f"- **CUDA Device Props ({p['index']}):** SMs=`{p['multi_processor_count']}`, "
                f"L2=`{l2_mb}`, SMEM/SM=`{smem_kb}`, max threads/SM=`{p['max_threads_per_multi_processor']}`, "
                f"regs/SM=`{p['regs_per_multiprocessor']}`"
            )

    os_info = data.get("os", {})
    tools = data.get("compilers_and_tools", {})
    py = data.get("python", {})
    lines.append("")
    lines.append("## 5. Operating System, Compilers & Software Stack")
    lines.append(f"- **OS:** `{os_info.get('pretty_name', platform.platform())}`")
    lines.append(f"- **Kernel:** `{os_info.get('kernel', platform.release())}`")
    for k, v in tools.items():
        if k == "loaded_modules":
            lines.append(f"- **Loaded Modules:** `{', '.join(v)}`")
        else:
            lines.append(f"- **{k}:** `{v}`")
    lines.append(f"- **Python:** `{py.get('version', '?')}` (`{py.get('executable', '?')}`)")
    if py.get("hpcagent_bench_source"):
        lines.append(f"- **hpcagent_bench source:** `{py['hpcagent_bench_source']}`")
    if py.get("key_packages"):
        lines.append("")
        lines.append("### Key Python & CUDA Packages")
        lines.append("| Package | Version |")
        lines.append("| :--- | :--- |")
        for pkg, ver in sorted(py["key_packages"].items(), key=lambda kv: kv[0].lower()):
            lines.append(f"| `{pkg}` | `{ver}` |")

    env_vars = data.get("environment_variables", {})
    if env_vars:
        lines.append("")
        lines.append("## 6. Relevant Runtime Environment Variables")
        for k, v in sorted(env_vars.items()):
            lines.append(f"- `{k}={v}`")

    lines.append("")
    return "\n".join(lines)


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--role", default="GPU Evaluation", help="Role label (e.g., 'GPU Evaluation', 'Numba CPU Baseline')")
    parser.add_argument("--repo-dir", type=pathlib.Path, default=None, help="Git repository root (optional)")
    parser.add_argument("--command", default="", help="Exact CLI command invoked")
    parser.add_argument(
        "--config",
        action="append",
        default=[],
        metavar="KEY=VALUE",
        help="Run configuration key=value pairs (repeatable)",
    )
    parser.add_argument("--out-md", type=pathlib.Path, required=True, help="Output Markdown path")
    parser.add_argument("--out-json", type=pathlib.Path, required=True, help="Output JSON path")
    args = parser.parse_args()

    run_config: dict[str, str] = {}
    for item in args.config:
        k, sep, v = item.partition("=")
        if sep:
            run_config[k.strip()] = v.strip()

    now_local = datetime.datetime.now().astimezone()
    now_utc = datetime.datetime.now(datetime.timezone.utc)
    os_rel = _parse_os_release()

    payload: dict[str, Any] = {
        "schema": "hpcagent-bench-artifact-system-info-v1",
        "role": args.role,
        "timestamp_local": now_local.isoformat(timespec="seconds"),
        "timestamp_utc": now_utc.isoformat(timespec="seconds"),
        "hostname": socket.getfqdn(),
        "command": args.command,
        "run_config": run_config,
        "os": {
            "system": platform.system(),
            "kernel": platform.uname().release,
            "uname": " ".join(platform.uname()),
            "pretty_name": os_rel.get("PRETTY_NAME", platform.platform()),
            "id": os_rel.get("ID", ""),
            "version_id": os_rel.get("VERSION_ID", ""),
        },
        "slurm": _collect_slurm(),
        "cpu": _collect_cpu(),
        "memory": _collect_memory(),
        "gpu": _collect_gpu(),
        "compilers_and_tools": _collect_compilers_and_tools(),
        "python": _collect_python_packages(),
        "environment_variables": _collect_env_vars(),
        "git": _collect_git(args.repo_dir),
    }

    args.out_json.parent.mkdir(parents=True, exist_ok=True)
    args.out_md.parent.mkdir(parents=True, exist_ok=True)
    args.out_json.write_text(json.dumps(payload, indent=2) + "\n", encoding="utf-8")
    args.out_md.write_text(_render_markdown(payload), encoding="utf-8")
    print(f"System info saved -> {args.out_md} (+ {args.out_json})", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
