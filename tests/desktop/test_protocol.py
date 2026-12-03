from __future__ import annotations

import io
import json
import os
from pathlib import Path, PureWindowsPath
from uuid import UUID

import pytest

from dataforge.desktop.protocol import (
    MAX_PAYLOAD_BYTES,
    PROTOCOL_VERSION,
    ProtocolFault,
    decode_payload,
    encode_frame,
    parse_request,
    read_frame,
)

_FIXTURE = (
    Path(__file__).parents[2]
    / "apps"
    / "desktop"
    / "protocol"
    / "dataforge.desktop.v1.json"
)


class SplitReader:
    def __init__(self, payload: bytes, chunk_size: int = 1) -> None:
        self._stream = io.BytesIO(payload)
        self._chunk_size = chunk_size

    def read(self, size: int = -1) -> bytes:
        return self._stream.read(min(size, self._chunk_size))


def _request(**overrides: object) -> dict[str, object]:
    return {
        "protocol": PROTOCOL_VERSION,
        "type": "request",
        "id": "a6e5b9b6-4df6-47c5-92ec-0ab1e18b795d",
        "method": "health.ping",
        "payload": {},
        **overrides,
    }


@pytest.mark.parametrize("chunk_size", [1, 2, 3, 7])
def test_frame_reader_handles_split_prefix_and_payload(chunk_size: int) -> None:
    frame = encode_frame(b'{"type":"hello"}')
    reader = SplitReader(frame, chunk_size)

    assert read_frame(reader) == b'{"type":"hello"}'
    assert read_frame(reader) is None


def test_multiple_frames_are_read_sequentially() -> None:
    first = encode_frame(b"one")
    second = encode_frame(b"two")
    reader = io.BytesIO(first + second)

    assert read_frame(reader) == b"one"
    assert read_frame(reader) == b"two"
    assert read_frame(reader) is None


def test_frame_reader_accepts_one_megabyte_and_rejects_oversize() -> None:
    body = b"x" * MAX_PAYLOAD_BYTES
    assert read_frame(io.BytesIO(encode_frame(body))) == body

    with pytest.raises(ProtocolFault) as exc_info:
        read_frame(io.BytesIO((MAX_PAYLOAD_BYTES + 1).to_bytes(4, "big")))
    assert exc_info.value.code == "DF616"


@pytest.mark.parametrize(
    "frame,code",
    [
        (b"\x00\x00\x00\x00", "DF615"),
        (b"\x00\x00", "DF615"),
        (b"\x00\x00\x00\x04ab", "DF615"),
    ],
    ids=["zero-length", "partial-prefix", "partial-payload"],
)
def test_frame_reader_rejects_zero_or_truncated_frames(frame: bytes, code: str) -> None:
    with pytest.raises(ProtocolFault) as exc_info:
        read_frame(io.BytesIO(frame))
    assert exc_info.value.code == code


@pytest.mark.parametrize(
    "payload,code",
    [
        (b"\xff", "DF617"),
        (b"{", "DF617"),
        (b'{"a":1,"a":2}', "DF617"),
        (b'{"value":NaN}', "DF617"),
        (b'{"value":Infinity}', "DF617"),
        (b"[]", "DF618"),
    ],
    ids=["invalid-utf8", "malformed-json", "duplicate-keys", "nan", "infinity", "wrong-root"],
)
def test_payload_decoder_fails_closed(payload: bytes, code: str) -> None:
    with pytest.raises(ProtocolFault) as exc_info:
        parse_request(payload)
    assert exc_info.value.code == code


@pytest.mark.parametrize(
    "override,code",
    [
        ({"protocol": "other.v9"}, "DF614"),
        ({"type": "event"}, "DF618"),
        ({"method": "tool.call"}, "DF619"),
        ({"id": "not-a-uuid"}, "DF618"),
        ({"payload": []}, "DF618"),
        ({"payload": {"path": "/private"}}, "DF618"),
        ({"extra": True}, "DF618"),
        ({"method": 1}, "DF618"),
    ],
    ids=["wrong-protocol", "wrong-type", "unknown-method", "bad-id", "wrong-payload", "path-payload-denied", "extra-field", "wrong-method-type"],
)
def test_request_validation_maps_stable_diagnostics(
    override: dict[str, object], code: str
) -> None:
    with pytest.raises(ProtocolFault) as exc_info:
        parse_request(json.dumps(_request(**override)).encode())
    assert exc_info.value.code == code


def test_request_id_is_a_uuid_and_round_trips_exactly() -> None:
    request = parse_request(json.dumps(_request()).encode())
    assert UUID(request.request_id)
    assert request.request_id == "a6e5b9b6-4df6-47c5-92ec-0ab1e18b795d"


def test_golden_fixture_matches_protocol_request_response() -> None:
    fixture = json.loads(_FIXTURE.read_text(encoding="utf-8"))
    assert fixture["protocol"] == PROTOCOL_VERSION
    request = parse_request(json.dumps(fixture["request"]).encode())
    assert request.method == "health.ping"
    assert fixture["response"]["id"] == request.request_id
    assert fixture["error_response"]["diagnostics"][0]["code"] == "DF617"


def test_json_payload_rejects_non_object_and_non_finite_values() -> None:
    with pytest.raises(ProtocolFault):
        decode_payload(b"null")
    with pytest.raises(ProtocolFault):
        decode_payload(b'{"value":-Infinity}')


@pytest.mark.parametrize(
    "method,payload",
    [
        ("search.query", {"workspace": os.path.abspath("/tmp/work"), "manifest_artifact_id": "manifest-1", "manifest_content_hash": "sha256:abc", "query": "hello", "limit": "20", "cursor": ""}),
        ("export.prepare", {"workspace": os.path.abspath("/tmp/work"), "manifest_artifact_id": "manifest-1", "manifest_content_hash": "sha256:abc"}),
        ("export.run", {"workspace": os.path.abspath("/tmp/work"), "manifest_artifact_id": "manifest-1", "manifest_content_hash": "sha256:abc", "destination_root": os.path.abspath("/tmp/exports")}),
        ("diagnostics.status", {"workspace": os.path.abspath("/tmp/work")}),
        ("diagnostics.doctor", {"workspace": os.path.abspath("/tmp/work")}),
        ("diagnostics.verify", {"workspace": os.path.abspath("/tmp/work"), "kind": "artifact", "identifier": "artifact-1"}),
        ("diagnostics.fix_safe", {"workspace": os.path.abspath("/tmp/work"), "confirmation": "REVALIDATE_STALE_CACHE_MAPPINGS", "expected_count": "1"}),
        ("dataset.search_names", {"workspace": os.path.abspath("/tmp/work"), "query": "JFK", "limit": "20", "cursor": ""}),
        ("dataset.rename", {"workspace": os.path.abspath("/tmp/work"), "manifest_artifact_id": "manifest-1", "display_name": "Lecture notes"}),
    ],
)
def test_d5_methods_have_explicit_typed_payloads(method: str, payload: dict[str, str]) -> None:
    request = _request(method=method, payload=payload)
    parsed = parse_request(json.dumps(request).encode())
    assert parsed.method == method
    assert parsed.payload == payload


@pytest.mark.parametrize(
    "method,payload",
    [
        ("search.query", {"workspace": os.path.abspath("/tmp/work"), "manifest_artifact_id": "manifest-1", "manifest_content_hash": "sha256:abc", "query": "hello", "limit": "21", "cursor": ""}),
        ("search.query", {"workspace": os.path.abspath("/tmp/work"), "manifest_artifact_id": "manifest-1", "manifest_content_hash": "sha256:abc", "query": "", "limit": "10", "cursor": ""}),
        ("export.run", {"workspace": os.path.abspath("/tmp/work"), "manifest_artifact_id": "manifest-1", "manifest_content_hash": "sha256:abc", "destination_root": "relative"}),
        ("diagnostics.verify", {"workspace": os.path.abspath("/tmp/work"), "kind": "all", "identifier": "artifact-1"}),
        ("diagnostics.fix_safe", {"workspace": os.path.abspath("/tmp/work"), "confirmation": "yes", "expected_count": "1"}),
        ("diagnostics.fix_safe", {"workspace": os.path.abspath("/tmp/work"), "confirmation": "REVALIDATE_STALE_CACHE_MAPPINGS", "expected_count": "11"}),
        ("dataset.search_names", {"workspace": os.path.abspath("/tmp/work"), "query": "", "limit": "20", "cursor": ""}),
        ("dataset.search_names", {"workspace": os.path.abspath("/tmp/work"), "query": "JFK", "limit": "21", "cursor": ""}),
        ("dataset.rename", {"workspace": os.path.abspath("/tmp/work"), "manifest_artifact_id": "manifest-1", "display_name": "x" * 121}),
    ],
)
def test_d5_methods_reject_unbounded_or_ambiguous_inputs(method: str, payload: dict[str, str]) -> None:
    with pytest.raises(ProtocolFault) as exc_info:
        parse_request(json.dumps(_request(method=method, payload=payload)).encode())
    assert exc_info.value.code == "DF618"


@pytest.mark.parametrize(
    "method,payload",
    [
        ("plugin.list", {}),
        ("plugin.developer_mode.set", {"enabled": "false", "confirmation": "OWNER_CONFIRMED_DEVELOPER_MODE"}),
        ("plugin.invoke", {"plugin_id": "sample-plugin", "payload": {"text": "hello"}}),
        ("plugin.repository.inspect", {"repository_url": "https://example.invalid/plugin"}),
        ("plugin.capability.install", {
            "capability": "documents",
            "network_consent": "true",
            "confirmation": "INSTALL_FIRST_PARTY_CAPABILITY",
        }),
        ("plugin.install.status", {"install_id": "a6e5b9b6-4df6-47c5-92ec-0ab1e18b795d"}),
        ("plugin.repository.install", {
            "repository_url": "https://example.invalid/plugin",
            "revision": "a" * 40,
            "manifest_sha256": "b" * 64,
            "tree_sha256": "c" * 64,
            "confirmation": "INSTALL_PINNED_PLUGIN_REVISION",
        }),
        ("plugin.trust_revision", {
            "plugin_id": "sample-plugin",
            "repository_url": "https://example.invalid/plugin",
            "revision": "a" * 40,
            "confirmation": "TRUST_EXACT_PLUGIN_REVISION",
        }),
        ("plugin.remove", {
            "plugin_id": "sample-plugin",
            "confirmation": "REMOVE_PLUGIN_RUNTIME_ONLY",
        }),
    ],
)
def test_plugin_manager_methods_validate_exact_typed_payloads(
    method: str, payload: dict[str, object]
) -> None:
    parsed = parse_request(json.dumps(_request(method=method, payload=payload)).encode())
    assert parsed.method == method
    assert parsed.payload == payload


@pytest.mark.parametrize(
    "payload",
    [
        {"plugin_id": "sample-plugin", "payload": ["hello"]},
        {"plugin_id": "sample-plugin", "payload": {"text": "hello"}, "entrypoint": "evil:run"},
        {"plugin_id": "Sample-plugin", "payload": {"text": "hello"}},
    ],
)
def test_plugin_invoke_rejects_non_object_or_unbounded_routing_fields(payload) -> None:
    with pytest.raises(ProtocolFault) as exc_info:
        parse_request(json.dumps(_request(method="plugin.invoke", payload=payload)).encode())
    assert exc_info.value.code == "DF618"


@pytest.mark.parametrize(
    "method,payload",
    [
        ("plugin.repository.inspect", {"repository_url": "file:///tmp/repo"}),
        ("plugin.repository.install", {
            "repository_url": "https://example.invalid/plugin",
            "revision": "HEAD",
            "manifest_sha256": "b" * 64,
            "tree_sha256": "c" * 64,
            "confirmation": "INSTALL_PINNED_PLUGIN_REVISION",
        }),
        ("plugin.repository.install", {
            "repository_url": "https://example.invalid/plugin",
            "revision": "a" * 40,
            "manifest_sha256": "b" * 64,
            "tree_sha256": "c" * 64,
            "confirmation": "yes",
        }),
        ("plugin.developer_mode.set", {"enabled": "true", "confirmation": ""}),
        ("plugin.install.status", {"install_id": "not-an-id"}),
        ("plugin.trust_revision", {
            "plugin_id": "sample-plugin",
            "repository_url": "https://example.invalid/plugin",
            "revision": "a" * 40,
            "confirmation": "REMOVE_PLUGIN_RUNTIME_ONLY",
        }),
    ],
)
def test_plugin_manager_rejects_noncanonical_or_unconfirmed_payloads(
    method: str, payload: dict[str, str]
) -> None:
    with pytest.raises(ProtocolFault) as exc_info:
        parse_request(json.dumps(_request(method=method, payload=payload)).encode())
    assert exc_info.value.code == "DF618"


def test_path_fields_accept_windows_absolute_paths_and_reject_relative(monkeypatch) -> None:
    import dataforge.desktop.protocol as proto

    monkeypatch.setattr(proto, "Path", PureWindowsPath)
    parsed = parse_request(
        json.dumps(
            _request(
                method="workspace.init",
                payload={"workspace": r"C:\Users\runneradmin\AppData\Local\Temp\ws"},
            )
        ).encode()
    )
    assert parsed.payload["workspace"] == r"C:\Users\runneradmin\AppData\Local\Temp\ws"

    with pytest.raises(ProtocolFault) as exc_info:
        parse_request(
            json.dumps(
                _request(method="workspace.init", payload={"workspace": r"C:relative\ws"})
            ).encode()
        )
    assert exc_info.value.code == "DF618"


@pytest.mark.parametrize(
    ("method", "payload"),
    [
        ("studio.hf.status", {"workspace": os.path.abspath("/tmp/ws"), "verify": "maybe"}),
        ("studio.hf.auth", {"workspace": os.path.abspath("/tmp/ws"), "action": "delete"}),
        ("studio.hf.search", {"workspace": os.path.abspath("/tmp/ws"), "query": "qwen", "kind": "space"}),
        ("studio.hf.search", {"workspace": os.path.abspath("/tmp/ws"), "query": "qwen", "limit": "99"}),
        ("studio.hf.pull", {"workspace": os.path.abspath("/tmp/ws"), "repo_id": "a/b", "revision": "main"}),
        (
            "studio.hf.pull",
            {"workspace": os.path.abspath("/tmp/ws"), "repo_id": "a/b", "revision": "a" * 64},
        ),
        (
            "studio.hf.push",
            {
                "workspace": os.path.abspath("/tmp/ws"),
                "repo_id": "a/b",
                "artifact_kind": "lora_adapter",
                "confirmation": "WRONG",
            },
        ),
        (
            "studio.hf.push",
            {
                "workspace": os.path.abspath("/tmp/ws"),
                "repo_id": "a/b",
                "artifact_kind": "pickle_raw",
                "confirmation": "PUSH_HUGGINGFACE_HUB",
            },
        ),
    ],
)
def test_studio_hf_protocol_rejects_invalid_payloads(
    method: str, payload: dict[str, str]
) -> None:
    with pytest.raises(ProtocolFault) as exc_info:
        parse_request(json.dumps(_request(method=method, payload=payload)).encode())
    assert exc_info.value.code == "DF618"


def test_studio_hf_protocol_accepts_valid_requests() -> None:
    sha40 = "0123456789abcdef0123456789abcdef01234567"
    parsed_pull = parse_request(
        json.dumps(
            _request(
                method="studio.hf.pull",
                payload={
                    "workspace": os.path.abspath("/tmp/ws"),
                    "repo_id": "Qwen/Qwen2.5-0.5B-Instruct",
                    "revision": sha40,
                    "kind": "model",
                    "files": "",
                },
            )
        ).encode()
    )
    assert parsed_pull.method == "studio.hf.pull"
    assert parsed_pull.payload["revision"] == sha40

    parsed_push = parse_request(
        json.dumps(
            _request(
                method="studio.hf.push",
                payload={
                    "workspace": os.path.abspath("/tmp/ws"),
                    "repo_id": "alice/my-lora",
                    "artifact_kind": "lora_adapter",
                    "run_id": "ft-1",
                    "private": "true",
                    "license": "apache-2.0",
                    "confirmation": "PUSH_HUGGINGFACE_HUB",
                },
            )
        ).encode()
    )
    assert parsed_push.method == "studio.hf.push"


@pytest.mark.parametrize(
    ("method", "payload"),
    [
        ("secrets.status", {"workspace": os.path.abspath("/tmp/ws"), "slot": "bad slot!"}),
        ("secrets.set", {"workspace": os.path.abspath("/tmp/ws"), "slot": "../escape", "value": "abc"}),
        ("secrets.set", {"workspace": os.path.abspath("/tmp/ws"), "slot": "ssh_key:default", "value": "   "}),
        ("secrets.delete", {"workspace": os.path.abspath("/tmp/ws"), "slot": "unknown_slot"}),
        (
            "studio.ssh.configure",
            {"workspace": os.path.abspath("/tmp/ws"), "host_key_policy": "off"},
        ),
        (
            "studio.ssh.configure",
            {"workspace": os.path.abspath("/tmp/ws"), "port": "99999"},
        ),
        (
            "studio.ssh.configure",
            {"workspace": os.path.abspath("/tmp/ws"), "known_hosts_path": "relative/known_hosts"},
        ),
        (
            "studio.ssh.configure",
            {"workspace": os.path.abspath("/tmp/ws"), "hostname": "-oProxyCommand=bad"},
        ),
        (
            "studio.colab.configure",
            {"workspace": os.path.abspath("/tmp/ws"), "execution_mode": "invalid_mode"},
        ),
    ],
)
def test_ssh_and_secrets_protocol_rejects_invalid_payloads(
    method: str, payload: dict[str, str]
) -> None:
    with pytest.raises(ProtocolFault) as exc_info:
        parse_request(json.dumps(_request(method=method, payload=payload)).encode())
    assert exc_info.value.code == "DF618"


def test_ssh_and_secrets_protocol_accepts_valid_requests() -> None:
    pem = "-----BEGIN OPENSSH PRIVATE KEY-----\nb3BlbnNzaC1rZXktdjE=\n-----END OPENSSH PRIVATE KEY-----"
    req_set = parse_request(
        json.dumps(
            _request(
                method="secrets.set",
                payload={"workspace": os.path.abspath("/tmp/ws"), "slot": "ssh_key:default", "value": pem},
            )
        ).encode()
    )
    assert req_set.method == "secrets.set"
    assert req_set.payload["value"] == pem

    req_cfg = parse_request(
        json.dumps(
            _request(
                method="studio.ssh.configure",
                payload={
                    "workspace": os.path.abspath("/tmp/ws"),
                    "host_id": "pod1",
                    "hostname": "gpu.example.net",
                    "port": "2222",
                    "username": "ubuntu",
                    "remote_work_dir": "~/runs",
                    "remote_python": "python3",
                    "host_key_policy": "accept_new",
                    "known_hosts_path": os.path.abspath("/Users/test/.ssh/known_hosts"),
                    "connect_timeout_s": "20",
                    "set_as_default_mode": "true",
                },
            )
        ).encode()
    )
    assert req_cfg.method == "studio.ssh.configure"

    req_mode = parse_request(
        json.dumps(
            _request(
                method="studio.colab.configure",
                payload={"workspace": os.path.abspath("/tmp/ws"), "execution_mode": "ssh_remote"},
            )
        ).encode()
    )
    assert req_mode.payload["execution_mode"] == "ssh_remote"


@pytest.mark.parametrize(
    ("method", "payload", "key", "valid"),
    [
        ("studio.colab.configure", {}, "idle_timeout_minutes", "240"),
        ("studio.colab.exec_cell", {"code": "pass"}, "timeout_s", "600"),
        ("studio.notebook.export", {"base_model": "model"}, "lisa_layers", "64"),
        ("studio.notebook.export", {"base_model": "model"}, "epochs", "20"),
        ("studio.notebook.export", {"base_model": "model"}, "lora_r", "128"),
        ("studio.vector.edit", {"vector_id": "v", "scale": "1", "normalize": "false"}, "keep_top_k", "1"),
        ("studio.ssh.configure", {}, "port", "65535"),
        ("studio.ssh.configure", {}, "connect_timeout_s", "120"),
    ],
)
def test_oversized_numeric_strings_are_protocol_faults(method, payload, key, valid):
    payload = {"workspace": os.path.abspath("/tmp/ws"), **payload, key: valid}
    assert parse_request(json.dumps(_request(method=method, payload=payload)).encode()).method == method
    payload[key] = "9" * 5000
    with pytest.raises(ProtocolFault) as error:
        parse_request(json.dumps(_request(method=method, payload=payload)).encode())
    assert error.value.code == "DF618"


def test_numeric_conversion_failure_is_a_protocol_fault(monkeypatch):
    from dataforge.desktop import protocol

    def failed_conversion(_value):
        raise ValueError("integer conversion failed")

    monkeypatch.setattr(protocol, "int", failed_conversion, raising=False)
    with pytest.raises(ProtocolFault) as error:
        protocol._decimal_int("12", 2)
    assert error.value.code == "DF618"
