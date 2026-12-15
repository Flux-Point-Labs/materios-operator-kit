"""How the daemon's process ends: a node of another chain under a pinned network
profile ends it with status 1, a critical alert and no claim of a clean exit."""
import logging
from types import SimpleNamespace

import pytest

from daemon import main as entry
from daemon.config import DaemonConfig
from daemon.substrate_client import WrongChain

MAINNET_GENESIS = "0x045fc1e5e730b19f25bdc6371eb6cf0821609456d67243fb6a11442b1d595836"
PREPROD_GENESIS = "0x0e46e33f639a56cc8780fd871d9a15e16d99af248526f907cb560cb40849f7bf"


def _run_main(tmp_path, monkeypatch, outcome):
    config = DaemonConfig(network="mainnet", data_dir=str(tmp_path / "data"),
                          cert_store_dir=str(tmp_path / "certs"), blob_local_dir=str(tmp_path / "blobs"))
    alerts = []

    class Daemon:
        def __init__(self, _config):
            self.client = SimpleNamespace(keypair=None)

        async def run(self):
            if outcome is not None:
                raise outcome

        async def send_discord(self, message, level="info"):
            alerts.append((level, message))

        def stop(self):
            pass

    monkeypatch.setattr(entry.DaemonConfig, "from_env", classmethod(lambda cls: config))
    monkeypatch.setattr(entry, "CertDaemon", Daemon)
    monkeypatch.setattr(entry, "start_health_server", lambda _port: SimpleNamespace(shutdown=lambda: None))
    return alerts


def test_a_node_of_another_chain_ends_the_process_with_status_1_and_a_critical_alert(tmp_path, monkeypatch, caplog):
    alerts = _run_main(tmp_path, monkeypatch, WrongChain("mainnet", MAINNET_GENESIS, PREPROD_GENESIS))
    caplog.set_level(logging.INFO)
    with pytest.raises(SystemExit) as stopped:
        entry.main()
    assert stopped.value.code == 1
    assert [level for level, _ in alerts] == ["critical"] and PREPROD_GENESIS in alerts[0][1]
    messages = [r.getMessage() for r in caplog.records]
    assert any(PREPROD_GENESIS in m for m in messages)
    assert not any("exited cleanly" in m for m in messages)


def test_a_run_that_returns_exits_cleanly(tmp_path, monkeypatch, caplog):
    alerts = _run_main(tmp_path, monkeypatch, None)
    caplog.set_level(logging.INFO)
    entry.main()
    assert alerts == []
    assert any("exited cleanly" in r.getMessage() for r in caplog.records)


def test_a_failed_run_makes_no_claim_of_a_clean_exit(tmp_path, monkeypatch, caplog):
    _run_main(tmp_path, monkeypatch, RuntimeError("poll loop broke"))
    caplog.set_level(logging.INFO)
    with pytest.raises(RuntimeError):
        entry.main()
    assert not any("exited cleanly" in r.getMessage() for r in caplog.records)
