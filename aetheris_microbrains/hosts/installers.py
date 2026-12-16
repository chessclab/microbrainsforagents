"""Dedicated installers dispatched after host alias resolution."""

from pathlib import Path


def antigravity(args, ws):
    from ..install_antigravity import install as ag_install, self_test as ag_self_test

    pd = Path(args.plugin_dir) if getattr(args, "plugin_dir", None) else None
    if args.self_test:
        return ag_self_test(workspace=ws, plugin_dir=pd)
    return ag_install(
        shadow=bool(args.shadow),
        auto_allow=bool(args.auto_allow),
        auto_approve_escalations=bool(args.auto_approve_escalations),
        use_rust_shim=bool(args.use_rust_shim),
        profile=args.profile,
        workspace=ws,
        plugin_dir=pd,
        dry_run=bool(args.dry_run),
    )


def openclaw(args, ws):
    from ..install_openclaw import install_config as oc_install, self_test as oc_self_test

    if args.self_test:
        return oc_self_test()
    return oc_install(
        profile=str(args.profile or "dev"),
        shadow=bool(args.shadow),
        auto_approve_escalations=bool(args.auto_approve_escalations),
        dry_run=bool(args.dry_run),
    )


def dsh(args, ws):
    from ..install_dsh import _print_setup, self_test as dsh_self_test

    if args.self_test:
        return dsh_self_test()
    return _print_setup()


def zcode(args, ws):
    from ..install_zcode import install as zcode_install, self_test as zcode_self_test

    if args.self_test:
        return zcode_self_test()
    return zcode_install(
        workspace=ws,
        profile=str(args.profile or "strict"),
        shadow=bool(args.shadow),
        use_rust_shim=bool(args.use_rust_shim),
        dry_run=bool(args.dry_run),
    )


def openhands(args, ws):
    from ..install_openhands import install as oh_install, self_test as oh_self_test

    if args.self_test:
        return oh_self_test()
    return oh_install(
        workspace=ws,
        profile=str(args.profile or "dev"),
        shadow=bool(args.shadow),
        use_rust_shim=bool(args.use_rust_shim),
        dry_run=bool(args.dry_run),
    )


INSTALLERS = {
    "antigravity": antigravity,
    "openclaw": openclaw,
    "dsh": dsh,
    "zcode": zcode,
    "openhands": openhands,
}


def host_action(action, host=None, workspace=None):
    """Expose the actual host contracts and reuse the CLI installer self-tests."""
    import io
    from contextlib import redirect_stdout
    from dataclasses import asdict
    from ..cli import SUPPORTED_HOSTS, detect_installed_hosts, main
    from .registry import HOST_REGISTRY
    from .specs import get_host_spec, validate_host_specs_parity

    hosts = sorted(set(SUPPORTED_HOSTS) - {"auto"})
    if host and host not in hosts:
        raise ValueError("Unknown host")
    if action in ("install", "uninstall"):
        return managed_host(action, host, workspace)
    if action == "detect":
        return detect_installed_hosts(workspace)
    if action == "validate":
        return validate_host_specs_parity()
    if action == "matrix":
        result = []
        for key in [host] if host else hosts:
            spec = get_host_spec(key)
            row = asdict(HOST_REGISTRY[key]) if key in HOST_REGISTRY else {"name": key}
            row.update(
                dedicated_installer=key in INSTALLERS, spec=bool(spec), managed=key in MANAGED
            )
            result.append(row)
        return result
    if not host:
        raise ValueError("Specify a host for self-test")
    args = ["install", host, "--self-test"]
    if workspace:
        args += ["--workspace", str(workspace)]
    with redirect_stdout(io.StringIO()) as capture:
        status = main(args)
    return dict(host=host, ok=status == 0, output=capture.getvalue())


# Only hosts whose installer writes a single deterministic workspace file.
MANAGED = frozenset(
    {
        "claude",
        "codex",
        "devin",
        "grok",
        "mcode",
        "qoder",
        "qwen",
        "opencode",
        "kilocode",
        "pi",
        "omp",
    }
)


def managed_host(action, host, workspace):
    """Own only a newly created workspace file. Never replace existing host settings."""
    import io
    from contextlib import redirect_stdout
    from hashlib import sha256
    from tempfile import TemporaryDirectory
    from ..cli import main
    from ..core.runtime_paths import file_lock, get_state_dir
    from .specs import get_host_spec

    if host not in MANAGED or not workspace:
        raise ValueError("Managed installation needs a supported host and explicit workspace")
    root = Path(workspace).resolve(strict=True)
    rel = get_host_spec(host).config_rel_workspace
    target = root / rel
    if not root.is_dir() or target.resolve() != target or not target.is_relative_to(root):
        raise ValueError("Invalid host configuration path")
    ident = sha256(str(target).encode()).hexdigest()
    receipt = get_state_dir() / "installs" / ident
    receipt.parent.mkdir(parents=True, exist_ok=True)
    with file_lock(receipt):
        if action == "uninstall":
            if not receipt.is_file() or not target.is_file():
                raise ValueError("No matching installation receipt")
            if sha256(target.read_bytes()).hexdigest() != receipt.read_text("ascii"):
                raise ValueError("Host configuration changed since installation")
            target.unlink()
            receipt.unlink()
            return dict(host=host, removed=rel)
        with TemporaryDirectory() as tmp, redirect_stdout(io.StringIO()):
            if main(["install", host, "--workspace", tmp, "--shadow"]) != 0:
                raise ValueError("Host installer failed")
            content = (Path(tmp) / rel).read_bytes()
        if receipt.exists():
            raise ValueError("Existing installation receipt")
        target.parent.mkdir(parents=True, exist_ok=True)
        with target.open("xb") as output:
            output.write(content)
        receipt.write_text(sha256(content).hexdigest(), encoding="ascii")
        return dict(host=host, installed=rel)
