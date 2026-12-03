"""OS Keychain storage, RAM zeroizing wrappers, and legacy `.secrets/` migration."""

from __future__ import annotations

import base64
import contextlib
import ctypes
import hashlib
import os
import re
import secrets as std_secrets
import shutil
import subprocess
import sys
from collections.abc import Callable
from pathlib import Path
from typing import Any, Protocol, Self, runtime_checkable

DEFAULT_KEYCHAIN_SERVICE = "com.dataforge.desktop"
SECRET_COLAB_TOKEN = "colab_oauth_token"
SECRET_GOOGLE_OAUTH_CLIENT = "google_oauth_client"
SECRET_HF_TOKEN = "hf_token"
WINDOWS_CREDENTIAL_MAX_BYTES = 2560
STANDARD_SECRET_SLOTS = (
    SECRET_COLAB_TOKEN,
    SECRET_GOOGLE_OAUTH_CLIENT,
    SECRET_HF_TOKEN,
)

_ACCOUNT_PART_RE = re.compile(r"^[A-Za-z0-9_.:-]{1,160}$")
_SSH_SLOT_RE = re.compile(r"^ssh_key:[A-Za-z0-9_.-]{1,80}$")
_LEGACY_FILE_MAP = {
    SECRET_COLAB_TOKEN: "colab_token.json",
    SECRET_GOOGLE_OAUTH_CLIENT: "google_oauth_client.json",
    SECRET_HF_TOKEN: "hf_token.secret",
}
_SECRET_TEXT_PATTERNS = (
    re.compile(r"(ya29\.|1//)[A-Za-z0-9\-._~+/]+=*"),
    re.compile(r"\bhf_[A-Za-z0-9]{10,}\b"),
    re.compile(r"\b(?:ghp|gho|ghu|ghs)_[A-Za-z0-9]{12,}\b"),
    re.compile(r"\bAIza[0-9A-Za-z\-_]{20,}\b"),
    re.compile(r"(?i)(bearer\s+|client_secret\s*[:=]\s*|api_key\s*[:=]\s*)\S+"),
)
_PAYLOAD_PREFIX = "dfsec1:"
_HEX_RE = re.compile(r"^[0-9a-fA-F]+$")


def ssh_key_slot(host_id: str) -> str:
    """Return a validated Keychain slot identifier for an SSH host profile."""
    cleaned = re.sub(r"[^A-Za-z0-9_.-]+", "_", str(host_id or "").strip()).strip("._-")
    if not cleaned:
        raise ValueError("host_id cannot be empty")
    return f"ssh_key:{cleaned[:80]}"


def is_allowed_secret_slot(slot: str) -> bool:
    """Return True when ``slot`` matches the fixed Keychain slot allowlist."""
    cleaned = str(slot or "").strip()
    return cleaned in STANDARD_SECRET_SLOTS or bool(_SSH_SLOT_RE.fullmatch(cleaned))


def validate_secret_slot(slot: str) -> str:
    """Validate and return a canonical Keychain slot identifier."""
    cleaned = str(slot or "").strip()
    if not is_allowed_secret_slot(cleaned):
        raise ValueError(
            "Unsupported secret slot; expected colab_oauth_token, google_oauth_client, hf_token, or ssh_key:<host_id>"
        )
    return cleaned


def encoded_payload_byte_size(value: str) -> int:
    """Return UTF-8 byte length of the Keychain-encoded ``dfsec1:`` payload."""
    return len(_encode_payload(value).encode("utf-8"))


def check_windows_keychain_compatibility(
    slot: str, value: str
) -> tuple[int, bool, str | None]:
    """Check whether ``value`` fits inside Windows Credential Manager's 2560-byte limit."""
    encoded_bytes = encoded_payload_byte_size(value)
    if encoded_bytes <= WINDOWS_CREDENTIAL_MAX_BYTES:
        return encoded_bytes, True, None
    hint = (
        " Use an Ed25519 SSH key instead of RSA 4096-bit for Windows Credential Manager compatibility."
        if str(slot or "").startswith("ssh_key:")
        else ""
    )
    warning = (
        f"Secret payload ({encoded_bytes} encoded bytes) exceeds Windows Credential Manager "
        f"{WINDOWS_CREDENTIAL_MAX_BYTES}-byte limit.{hint}"
    )
    return encoded_bytes, False, warning


def redact_secret_text(text: str) -> str:
    """Strip common credential patterns from logs or error messages."""
    cleaned = str(text or "")
    for idx, pattern in enumerate(_SECRET_TEXT_PATTERNS):
        if idx == len(_SECRET_TEXT_PATTERNS) - 1:
            cleaned = pattern.sub(r"\1[REDACTED]", cleaned)
        else:
            cleaned = pattern.sub("[REDACTED_TOKEN]", cleaned)
    return cleaned


def _validate_identifier(value: str, label: str) -> str:
    cleaned = str(value or "").strip()
    if not _ACCOUNT_PART_RE.fullmatch(cleaned):
        raise ValueError(f"Invalid {label} identifier for secret backend")
    return cleaned


class SecretValue:
    """Mutable secret holder that suppresses log formatting and zeroizes RAM on release."""

    def __init__(self, value: str | bytes | bytearray | memoryview) -> None:
        if isinstance(value, str):
            raw = value.encode("utf-8")
        elif isinstance(value, (bytes, bytearray, memoryview)):
            raw = bytes(value)
        else:
            raise TypeError("SecretValue expects str or bytes-like input")
        self._buf = bytearray(raw)
        self._zeroized = False

    def __len__(self) -> int:
        return len(self._buf)

    def __bool__(self) -> bool:
        return bool(self._buf) and not self._zeroized

    def __repr__(self) -> str:
        return "[REDACTED]"

    def __str__(self) -> str:
        return "[REDACTED]"

    def __format__(self, _spec: str) -> str:
        return "[REDACTED]"

    def reveal_bytes(self) -> bytes:
        """Return raw bytes while active (caller must not persist returned copy)."""
        if self._zeroized:
            raise ValueError("SecretValue has already been zeroized")
        return bytes(self._buf)

    def reveal_str(self) -> str:
        """Return UTF-8 text while active."""
        return self.reveal_bytes().decode("utf-8")

    def zeroize(self) -> None:
        """Overwrite backing buffer bytes with zeros and clear length."""
        if self._zeroized:
            return
        n = len(self._buf)
        if n > 0:
            arr = (ctypes.c_char * n).from_buffer(self._buf)
            try:
                ctypes.memset(ctypes.addressof(arr), 0, n)
            finally:
                del arr
            for i in range(len(self._buf)):
                self._buf[i] = 0
            self._buf.clear()
        self._zeroized = True

    def __enter__(self) -> Self:
        return self

    def __exit__(self, *_exc: object) -> None:
        self.zeroize()

    def __del__(self) -> None:
        with contextlib.suppress(BufferError, OSError, ValueError):
            self.zeroize()


def secure_wipe_file(path: Path) -> bool:
    """Zero-overwrite a regular file (never following symlinks) and unlink it."""
    if path.is_symlink():
        path.unlink(missing_ok=True)
        return True
    if not path.is_file():
        return False
    size = path.stat().st_size
    if size > 0:
        chunk = b"\x00" * min(size, 65536)
        with path.open("r+b") as fh:
            remaining = size
            while remaining > 0:
                to_write = min(remaining, len(chunk))
                fh.write(chunk[:to_write])
                remaining -= to_write
            fh.flush()
            os.fsync(fh.fileno())
    path.unlink(missing_ok=True)
    return True


@runtime_checkable
class SecretBackend(Protocol):
    backend_name: str

    def get(self, service: str, account: str) -> str | None: ...
    def set(self, service: str, account: str, value: str) -> None: ...
    def delete(self, service: str, account: str) -> bool: ...


def _encode_payload(value: str) -> str:
    b64 = base64.urlsafe_b64encode(value.encode("utf-8")).decode("ascii")
    return f"{_PAYLOAD_PREFIX}{b64}"


def _decode_payload(raw: str) -> str:
    text = raw.strip()
    if text.startswith("0x") and _HEX_RE.fullmatch(text[2:]):
        text = text[2:]
    if len(text) >= len(_PAYLOAD_PREFIX) * 2 and len(text) % 2 == 0 and _HEX_RE.fullmatch(text):
        try:
            decoded_hex = bytes.fromhex(text).decode("utf-8")
            if decoded_hex.startswith(_PAYLOAD_PREFIX):
                text = decoded_hex
        except (ValueError, UnicodeDecodeError):
            pass
    if text.startswith(_PAYLOAD_PREFIX):
        encoded = text[len(_PAYLOAD_PREFIX) :]
        return base64.urlsafe_b64decode(encoded.encode("ascii")).decode("utf-8")
    return raw


class MacOSKeychainBackend:
    """macOS Keychain backend powered by `/usr/bin/security` with stdin-only secret passing."""

    backend_name = "macos_keychain"

    def __init__(
        self,
        *,
        security_bin: str = "/usr/bin/security",
        runner: Callable[..., subprocess.CompletedProcess[str]] = subprocess.run,
    ) -> None:
        self.security_bin = security_bin
        self._runner = runner

    def is_available(self) -> bool:
        return sys.platform == "darwin" and os.path.isfile(self.security_bin)

    def get(self, service: str, account: str) -> str | None:
        svc = _validate_identifier(service, "service")
        acc = _validate_identifier(account, "account")
        proc = self._runner(
            [self.security_bin, "find-generic-password", "-s", svc, "-a", acc, "-w"],
            stdin=subprocess.DEVNULL,
            capture_output=True,
            text=True,
            encoding="utf-8",
            check=False,
        )
        if proc.returncode != 0:
            return None
        return _decode_payload(proc.stdout.rstrip("\r\n"))

    def set(self, service: str, account: str, value: str) -> None:
        svc = _validate_identifier(service, "service")
        acc = _validate_identifier(account, "account")
        with SecretValue(value) as sec:
            hex_payload = _encode_payload(sec.reveal_str()).encode("ascii").hex()
        # Pass the secret strictly over stdin interactive mode so `ps` argv never observes it.
        cmd_script = f'add-generic-password -U -s "{svc}" -a "{acc}" -X {hex_payload}\n'
        proc = self._runner(
            [self.security_bin, "-i"],
            input=cmd_script,
            capture_output=True,
            text=True,
            encoding="utf-8",
            check=False,
        )
        if proc.returncode != 0:
            raise OSError(f"macOS Keychain write failed (rc={proc.returncode})")

    def delete(self, service: str, account: str) -> bool:
        svc = _validate_identifier(service, "service")
        acc = _validate_identifier(account, "account")
        proc = self._runner(
            [self.security_bin, "delete-generic-password", "-s", svc, "-a", acc],
            stdin=subprocess.DEVNULL,
            capture_output=True,
            text=True,
            encoding="utf-8",
            check=False,
        )
        return proc.returncode == 0


class LinuxSecretServiceBackend:
    """Linux Secret Service backend via `secret-tool` (libsecret) with stdin-only secrets."""

    backend_name = "linux_secret_service"

    def __init__(
        self,
        *,
        secret_tool_bin: str | None = None,
        runner: Callable[..., subprocess.CompletedProcess[str]] = subprocess.run,
    ) -> None:
        self.secret_tool_bin = secret_tool_bin or shutil.which("secret-tool") or "secret-tool"
        self._runner = runner

    def is_available(self) -> bool:
        return sys.platform.startswith("linux") and bool(shutil.which(self.secret_tool_bin))

    def get(self, service: str, account: str) -> str | None:
        svc = _validate_identifier(service, "service")
        acc = _validate_identifier(account, "account")
        proc = self._runner(
            [self.secret_tool_bin, "lookup", "service", svc, "account", acc],
            stdin=subprocess.DEVNULL,
            capture_output=True,
            text=True,
            encoding="utf-8",
            check=False,
        )
        if proc.returncode != 0:
            return None
        return _decode_payload(proc.stdout.rstrip("\r\n"))

    def set(self, service: str, account: str, value: str) -> None:
        svc = _validate_identifier(service, "service")
        acc = _validate_identifier(account, "account")
        with SecretValue(value) as sec:
            payload = _encode_payload(sec.reveal_str())
        proc = self._runner(
            [
                self.secret_tool_bin,
                "store",
                "--label",
                f"DataForge ({acc})",
                "service",
                svc,
                "account",
                acc,
            ],
            input=payload,
            capture_output=True,
            text=True,
            encoding="utf-8",
            check=False,
        )
        if proc.returncode != 0:
            raise OSError(f"Linux secret-tool write failed (rc={proc.returncode})")

    def delete(self, service: str, account: str) -> bool:
        svc = _validate_identifier(service, "service")
        acc = _validate_identifier(account, "account")
        proc = self._runner(
            [self.secret_tool_bin, "clear", "service", svc, "account", acc],
            stdin=subprocess.DEVNULL,
            capture_output=True,
            text=True,
            encoding="utf-8",
            check=False,
        )
        return proc.returncode == 0


class _WinFileTime(ctypes.Structure):
    _fields_ = [
        ("dwLowDateTime", ctypes.c_uint32),
        ("dwHighDateTime", ctypes.c_uint32),
    ]


class _WinCredentialW(ctypes.Structure):
    _fields_ = [
        ("Flags", ctypes.c_uint32),
        ("Type", ctypes.c_uint32),
        ("TargetName", ctypes.c_wchar_p),
        ("Comment", ctypes.c_wchar_p),
        ("LastWritten", _WinFileTime),
        ("CredentialBlobSize", ctypes.c_uint32),
        ("CredentialBlob", ctypes.POINTER(ctypes.c_ubyte)),
        ("Persist", ctypes.c_uint32),
        ("AttributeCount", ctypes.c_uint32),
        ("Attributes", ctypes.c_void_p),
        ("TargetAlias", ctypes.c_wchar_p),
        ("UserName", ctypes.c_wchar_p),
    ]


class WindowsCredentialBackend:
    """Windows Credential Manager backend via ctypes advapi32 (no external deps)."""

    backend_name = "windows_credential_manager"
    MAX_CREDENTIAL_BLOB_BYTES = 2560  # CRED_MAX_CREDENTIAL_BLOB_SIZE (5 * 512)
    _CRED_TYPE_GENERIC = 1
    _CRED_PERSIST_LOCAL_MACHINE = 2

    def __init__(
        self,
        *,
        advapi32: Any | None = None,
        force_available: bool | None = None,
    ) -> None:
        self._advapi32 = advapi32
        self._force_available = force_available

    def is_available(self) -> bool:
        if self._force_available is not None:
            return bool(self._force_available)
        if self._advapi32 is not None:
            return True
        return os.name == "nt" and hasattr(ctypes, "WinDLL")

    def _get_advapi32(self) -> Any:
        if self._advapi32 is not None:
            return self._advapi32
        dll = ctypes.WinDLL("advapi32", use_last_error=True)  # type: ignore[attr-defined]
        dll.CredReadW.argtypes = [
            ctypes.c_wchar_p,
            ctypes.c_uint32,
            ctypes.c_uint32,
            ctypes.POINTER(ctypes.POINTER(_WinCredentialW)),
        ]
        dll.CredReadW.restype = ctypes.c_int
        dll.CredWriteW.argtypes = [
            ctypes.POINTER(_WinCredentialW),
            ctypes.c_uint32,
        ]
        dll.CredWriteW.restype = ctypes.c_int
        dll.CredDeleteW.argtypes = [
            ctypes.c_wchar_p,
            ctypes.c_uint32,
            ctypes.c_uint32,
        ]
        dll.CredDeleteW.restype = ctypes.c_int
        dll.CredFree.argtypes = [ctypes.c_void_p]
        dll.CredFree.restype = None
        self._advapi32 = dll
        return dll

    @staticmethod
    def _target(service: str, account: str) -> str:
        svc = _validate_identifier(service, "service")
        acc = _validate_identifier(account, "account")
        return f"{svc}/{acc}"

    def get(self, service: str, account: str) -> str | None:
        if not self.is_available():
            return None
        advapi32 = self._get_advapi32()
        p_cred = ctypes.POINTER(_WinCredentialW)()
        target = self._target(service, account)
        ok = advapi32.CredReadW(target, self._CRED_TYPE_GENERIC, 0, ctypes.byref(p_cred))
        if not ok:
            return None
        try:
            cred = p_cred.contents
            size = int(cred.CredentialBlobSize)
            if size <= 0 or not cred.CredentialBlob:
                return ""
            raw = ctypes.string_at(cred.CredentialBlob, size)
            return _decode_payload(raw.decode("utf-8"))
        finally:
            advapi32.CredFree(p_cred)

    def set(self, service: str, account: str, value: str) -> None:
        if not self.is_available():
            raise OSError("Windows Credential Manager unavailable on non-Windows host")
        target = self._target(service, account)
        user_name = _validate_identifier(account, "account")
        with SecretValue(value) as sec:
            blob_bytes = _encode_payload(sec.reveal_str()).encode("utf-8")
        if len(blob_bytes) > self.MAX_CREDENTIAL_BLOB_BYTES:
            raise ValueError(
                f"Secret payload ({len(blob_bytes)} bytes) exceeds Windows Credential Manager limit ({self.MAX_CREDENTIAL_BLOB_BYTES} bytes)"
            )
        blob_arr = (ctypes.c_ubyte * len(blob_bytes))(*blob_bytes)
        try:
            blob_ptr = (
                ctypes.cast(blob_arr, ctypes.POINTER(ctypes.c_ubyte))
                if len(blob_bytes) > 0
                else None
            )
            cred = _WinCredentialW(
                Flags=0,
                Type=self._CRED_TYPE_GENERIC,
                TargetName=target,
                Comment=None,
                LastWritten=_WinFileTime(0, 0),
                CredentialBlobSize=len(blob_bytes),
                CredentialBlob=blob_ptr,
                Persist=self._CRED_PERSIST_LOCAL_MACHINE,
                AttributeCount=0,
                Attributes=None,
                TargetAlias=None,
                UserName=user_name,
            )
            advapi32 = self._get_advapi32()
            ok = advapi32.CredWriteW(ctypes.byref(cred), 0)
            if not ok:
                err = ctypes.get_last_error() if hasattr(ctypes, "get_last_error") else 0
                raise OSError(f"CredWriteW failed (winerror={err})")
        finally:
            if len(blob_bytes) > 0:
                ctypes.memset(ctypes.addressof(blob_arr), 0, len(blob_bytes))

    def delete(self, service: str, account: str) -> bool:
        if not self.is_available():
            return False
        advapi32 = self._get_advapi32()
        target = self._target(service, account)
        return bool(advapi32.CredDeleteW(target, self._CRED_TYPE_GENERIC, 0))


class FileFallbackSecretBackend:
    """Strict 0700/0600 workspace `.secrets/` backend used for fallback or hermetic tests."""

    backend_name = "file_fallback"

    def __init__(self, workspace: str | Path) -> None:
        self.workspace = Path(workspace)
        self.secrets_dir = self.workspace / ".secrets"

    def slot_path(self, account: str) -> Path:
        slot = account.split(":", 1)[1] if ":" in account else account
        if slot in _LEGACY_FILE_MAP:
            return self.secrets_dir / _LEGACY_FILE_MAP[slot]
        safe = re.sub(r"[^A-Za-z0-9_.-]+", "_", slot).strip("._-") or "secret"
        return self.secrets_dir / f"{safe}.secret"

    def get(self, service: str, account: str) -> str | None:
        _validate_identifier(service, "service")
        _validate_identifier(account, "account")
        target = self.slot_path(account)
        if not target.is_file() or target.is_symlink():
            return None
        try:
            return target.read_text(encoding="utf-8")
        except OSError:
            return None

    def set(self, service: str, account: str, value: str) -> None:
        _validate_identifier(service, "service")
        _validate_identifier(account, "account")
        target = self.slot_path(account)
        if target.parent.is_symlink():
            raise OSError("Refusing to write secrets into symlinked directory")
        target.parent.mkdir(mode=0o700, parents=True, exist_ok=True)
        if os.name == "posix":
            os.chmod(target.parent, 0o700)
        tmp = target.with_name(f".{target.name}.{os.getpid()}.{std_secrets.token_hex(6)}.tmp")
        flags = os.O_WRONLY | os.O_CREAT | os.O_EXCL | getattr(os, "O_NOFOLLOW", 0)
        raw_bytes = value.encode("utf-8")
        fd = os.open(str(tmp), flags, 0o600)
        try:
            view = memoryview(raw_bytes)
            written = 0
            while written < len(view):
                n = os.write(fd, view[written:])
                if n <= 0:
                    raise OSError("Short write writing secret fallback file")
                written += n
            os.fsync(fd)
        except BaseException:
            with contextlib.suppress(OSError):
                os.close(fd)
            with contextlib.suppress(OSError):
                tmp.unlink(missing_ok=True)
            raise
        os.close(fd)
        if os.name == "posix":
            os.chmod(tmp, 0o600)
        tmp.replace(target)
        if os.name == "posix":
            os.chmod(target, 0o600)

    def delete(self, service: str, account: str) -> bool:
        _validate_identifier(service, "service")
        _validate_identifier(account, "account")
        target = self.slot_path(account)
        return secure_wipe_file(target)


class InMemorySecretBackend:
    """Ephemeral in-memory backend for isolated unit tests."""

    backend_name = "memory"

    def __init__(self) -> None:
        self._store: dict[tuple[str, str], str] = {}

    def get(self, service: str, account: str) -> str | None:
        return self._store.get((service, account))

    def set(self, service: str, account: str, value: str) -> None:
        _validate_identifier(service, "service")
        _validate_identifier(account, "account")
        self._store[(service, account)] = value

    def delete(self, service: str, account: str) -> bool:
        return self._store.pop((service, account), None) is not None


def _select_backend(workspace: Path, backend: SecretBackend | None) -> SecretBackend:
    if backend is not None:
        return backend
    mode = str(os.environ.get("DATAFORGE_SECRET_BACKEND") or "auto").strip().lower()
    if mode == "file":
        return FileFallbackSecretBackend(workspace)
    if mode == "memory":
        return InMemorySecretBackend()
    if mode == "auto" and os.environ.get("PYTEST_CURRENT_TEST"):
        # Keep pytest hermetic so unit tests never mutate the host login keychain.
        return FileFallbackSecretBackend(workspace)
    if sys.platform == "darwin":
        mac = MacOSKeychainBackend()
        if mac.is_available() or mode == "keychain":
            return mac
    elif sys.platform.startswith("linux"):
        lin = LinuxSecretServiceBackend()
        if lin.is_available() or mode == "keychain":
            return lin
    elif os.name == "nt":
        win = WindowsCredentialBackend()
        if win.is_available() or mode == "keychain":
            return win
    return FileFallbackSecretBackend(workspace)


class WorkspaceSecretVault:
    """Workspace-scoped secret store supporting OS Keychain and safe legacy migration."""

    def __init__(
        self,
        workspace: str | Path,
        *,
        backend: SecretBackend | None = None,
        service: str = DEFAULT_KEYCHAIN_SERVICE,
    ) -> None:
        self.workspace = Path(workspace)
        self.service = _validate_identifier(service, "service")
        try:
            resolved = str(self.workspace.resolve())
        except OSError:
            resolved = str(self.workspace)
        self.workspace_id = hashlib.sha256(resolved.encode("utf-8")).hexdigest()[:16]
        self.backend = _select_backend(self.workspace, backend)

    @property
    def backend_name(self) -> str:
        return self.backend.backend_name

    def account_key(self, slot: str) -> str:
        cleaned = _validate_identifier(slot, "slot")
        return f"{self.workspace_id}:{cleaned}"

    def set_text(self, slot: str, value: str) -> None:
        account = self.account_key(slot)
        self.backend.set(self.service, account, value)

    def get_secret(self, slot: str) -> SecretValue | None:
        account = self.account_key(slot)
        raw = self.backend.get(self.service, account)
        if raw is None:
            return None
        return SecretValue(raw)

    def has_secret(self, slot: str) -> bool:
        """Return True when ``slot`` exists without retaining the plaintext secret."""
        sec = self.get_secret(slot)
        if sec is None:
            return False
        sec.zeroize()
        return True

    def set_json(self, slot: str, payload: dict[str, Any]) -> None:
        self.set_text(slot, json_dumps_compact(payload))

    def get_json(self, slot: str) -> dict[str, Any] | None:
        sec = self.get_secret(slot)
        if sec is None:
            return None
        import json

        try:
            with sec:
                loaded = json.loads(sec.reveal_str())
        except (ValueError, json.JSONDecodeError):
            return None
        return dict(loaded) if isinstance(loaded, dict) else None

    def delete(self, slot: str) -> bool:
        account = self.account_key(slot)
        return self.backend.delete(self.service, account)

    def migrate_legacy_file(self, slot: str, legacy_path: str | Path) -> bool:
        """Migrate an unencrypted `.secrets/` file into Keychain, wiping the file only after readback."""
        if self.backend.backend_name == FileFallbackSecretBackend.backend_name:
            return False
        path = Path(legacy_path)
        if path.is_symlink() or not path.is_file():
            return False
        try:
            raw_text = path.read_text(encoding="utf-8")
        except OSError:
            return False
        if not raw_text.strip():
            return False
        with SecretValue(raw_text) as sec:
            self.set_text(slot, sec.reveal_str())
            verified = self.get_secret(slot)
            if verified is None:
                return False
            with verified:
                if verified.reveal_str() != sec.reveal_str():
                    return False
        secure_wipe_file(path)
        return True


def json_dumps_compact(payload: dict[str, Any]) -> str:
    import json

    return json.dumps(payload, indent=2) + "\n"
