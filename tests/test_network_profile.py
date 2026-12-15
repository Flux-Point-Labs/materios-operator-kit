"""What differs between the networks a daemon serves, chosen by MATERIOS_NETWORK.

Preprod is the default and behaves as it always has: its attestors bond toward
``OrinqReceipts.BondRequirement`` and sign immortal extrinsics. Mainnet admits
attestors through Root with no bond, and its accounts hold no MATRA, so the
daemon never bonds; it signs mortal extrinsics, so a signed extrinsic cannot be
replayed once it has expired. On every network ``join_committee`` is Root's call
(spec 228 on): the daemon never submits it and says once that it waits for Root.
"""
import asyncio
import gzip
import json
import queue
from pathlib import Path
from types import SimpleNamespace

import pytest
from scalecodec.base import ScaleBytes
from substrateinterface import SubstrateInterface

from daemon import cert_daemon
from daemon.cert_daemon import CertDaemon, WrongChain
from daemon.config import DaemonConfig, NETWORKS
from daemon.substrate_client import SubstrateClient
from tests.fake_chain import FakeChain, dialling_client, fake_endpoint, including_client

SPEC_242_METADATA = Path(__file__).parent / "fixtures" / "custody" / "materios" / "metadata_spec242.hex.gz"


def test_preprod_is_the_default_network(monkeypatch):
    monkeypatch.delenv("MATERIOS_NETWORK", raising=False)
    config = DaemonConfig.from_env()
    assert config.network == "preprod"
    assert config.profile.bonds and config.profile.mortal_period == 0


def test_mainnet_neither_bonds_nor_signs_immortal(monkeypatch):
    monkeypatch.setenv("MATERIOS_NETWORK", "mainnet")
    monkeypatch.setenv("SIGNER_URI", ATTESTOR_PHRASE)
    config = DaemonConfig.from_env()
    assert config.network == "mainnet"
    assert not config.profile.bonds and config.profile.mortal_period == 64


def test_an_unknown_network_is_refused(monkeypatch):
    monkeypatch.setenv("MATERIOS_NETWORK", "mainet")
    with pytest.raises(ValueError, match="MATERIOS_NETWORK"):
        DaemonConfig.from_env()


def test_every_network_has_a_profile():
    assert set(NETWORKS) == {"preprod", "mainnet"}


# --- the mainnet daemon's key and chain ----------------------------------------

ATTESTOR_PHRASE = "legal winner thank year wave sausage worth useful legal winner thank yellow"
MAINNET_GENESIS = "0x045fc1e5e730b19f25bdc6371eb6cf0821609456d67243fb6a11442b1d595836"
PREPROD_GENESIS = "0x0e46e33f639a56cc8780fd871d9a15e16d99af248526f907cb560cb40849f7bf"


@pytest.mark.parametrize("uri", [None, "", "//Alice", "//Bob//stash", "/Alice", " /0",
                                 "bottom drive obey lake curtain smoke basket hold race lonely fit walk",
                                 "bottom drive obey lake curtain smoke basket hold race lonely fit walk//Alice"])
def test_mainnet_refuses_a_missing_or_development_signer(monkeypatch, uri):
    monkeypatch.setenv("MATERIOS_NETWORK", "mainnet")
    if uri is None:
        monkeypatch.delenv("SIGNER_URI", raising=False)
    else:
        monkeypatch.setenv("SIGNER_URI", uri)
    with pytest.raises(ValueError, match="SIGNER_URI") as refused:
        DaemonConfig.from_env()
    assert "obey" not in str(refused.value)


def _chain_client(network, ledger):
    endpoint = fake_endpoint(ledger)
    client = SubstrateClient(DaemonConfig(network=network, rpc_url="ws://test-rpc:9944"))
    client._create_substrate_interface = endpoint
    client._backoff_sleep = lambda _seconds: None
    client._reconnect_max_attempts = 2
    return client, endpoint


def _node_switches_chain(ledger, endpoint, genesis):
    ledger.genesis = genesis
    for si in endpoint.opened:
        si.failure = BrokenPipeError(32, "Broken pipe")


def test_a_mainnet_client_refuses_a_node_of_another_chain_from_its_first_dial():
    ledger = FakeChain()
    ledger.genesis = PREPROD_GENESIS
    client, endpoint = _chain_client("mainnet", ledger)
    with pytest.raises(WrongChain, match=f"MATERIOS_NETWORK=mainnet.*{PREPROD_GENESIS}"):
        client.connect()
    assert endpoint.opened and all(si.closed for si in endpoint.opened)


@pytest.mark.parametrize("call", ["get_genesis_hash", "get_finalized_head_number"])
def test_a_mainnet_client_whose_node_comes_back_on_another_chain_stops_every_call(call):
    ledger = FakeChain()
    ledger.genesis = MAINNET_GENESIS
    client, endpoint = _chain_client("mainnet", ledger)
    assert client.connect()
    assert client.get_genesis_hash() == MAINNET_GENESIS
    _node_switches_chain(ledger, endpoint, PREPROD_GENESIS)
    with pytest.raises(WrongChain):
        getattr(client, call)()
    dials = len(endpoint.opened)
    for later in ("get_genesis_hash", "get_finalized_head_number"):
        with pytest.raises(WrongChain):
            getattr(client, later)()
    assert len(endpoint.opened) == dials, "a client that found another chain dials no more"


def test_a_mainnet_client_whose_write_redial_found_another_chain_reads_nothing_more_on_its_live_read_conn():
    ledger = FakeChain()
    ledger.genesis = MAINNET_GENESIS
    client, endpoint = _chain_client("mainnet", ledger)
    assert client.connect()
    write, read = endpoint.opened
    ledger.genesis = PREPROD_GENESIS
    write.failure = BrokenPipeError(32, "Broken pipe")
    with pytest.raises(WrongChain):
        client.keepalive()
    reads = len(read.calls)
    with pytest.raises(WrongChain):
        client.get_finalized_head_number()
    assert len(read.calls) == reads


def test_a_preprod_client_follows_its_node_onto_a_reset_chain():
    ledger = FakeChain()
    client, endpoint = _chain_client("preprod", ledger)
    assert client.connect()
    _node_switches_chain(ledger, endpoint, PREPROD_GENESIS)
    assert client.get_genesis_hash() == PREPROD_GENESIS


def test_preprod_keeps_its_development_default(monkeypatch):
    monkeypatch.delenv("MATERIOS_NETWORK", raising=False)
    monkeypatch.delenv("SIGNER_URI", raising=False)
    assert DaemonConfig.from_env().signer_uri == "//Alice"


def _genesis_daemon(tmp_path, network, live, stored=""):
    daemon = CertDaemon.__new__(CertDaemon)
    daemon.config = DaemonConfig(network=network, data_dir=str(tmp_path))
    daemon.client = SimpleNamespace(get_genesis_hash=lambda: live)
    daemon._stored_chain_genesis = stored
    daemon.last_processed_block = 41
    daemon.pending = {"0x01": object()}
    daemon._notified_ids = {"0x01": 1}
    return daemon


@pytest.mark.parametrize("live", [PREPROD_GENESIS, "0x" + "00" * 32])
def test_mainnet_stops_on_a_node_of_another_chain_and_keeps_its_state(tmp_path, live):
    daemon = _genesis_daemon(tmp_path, "mainnet", live, stored=MAINNET_GENESIS)
    with pytest.raises(WrongChain, match=f"MATERIOS_NETWORK=mainnet.*{live}"):
        daemon.verify_chain_genesis_or_wipe()
    assert not hasattr(daemon, "_live_chain_genesis")
    assert daemon.last_processed_block == 41 and daemon.pending and daemon._notified_ids


def test_a_client_that_already_found_another_chain_stops_the_startup_check_at_once(tmp_path, monkeypatch):
    refused = WrongChain("mainnet", MAINNET_GENESIS, PREPROD_GENESIS)

    def read():
        raise refused
    daemon = _genesis_daemon(tmp_path, "mainnet", None, stored=MAINNET_GENESIS)
    daemon.client = SimpleNamespace(get_genesis_hash=read)
    slept = []
    monkeypatch.setattr(cert_daemon.time, "sleep", slept.append)
    with pytest.raises(WrongChain):
        daemon.verify_chain_genesis_or_wipe()
    assert slept == []


def test_mainnet_runs_on_its_own_genesis(tmp_path):
    daemon = _genesis_daemon(tmp_path, "mainnet", MAINNET_GENESIS, stored=MAINNET_GENESIS)
    daemon.verify_chain_genesis_or_wipe()
    assert daemon._live_chain_genesis == MAINNET_GENESIS
    assert daemon.last_processed_block == 41


def test_preprod_follows_a_reset_chain(tmp_path):
    daemon = _genesis_daemon(tmp_path, "preprod", "0x" + "00" * 32, stored=PREPROD_GENESIS)
    daemon.verify_chain_genesis_or_wipe()
    assert daemon._live_chain_genesis == "0x" + "00" * 32
    assert daemon.last_processed_block == 0 and not daemon.pending


# --- signing ----------------------------------------------------------------


def _hash(number: int) -> str:
    return f"0x{number:064x}"


class Node:
    """A websocket onto a node running spec 242 whose best block is ``best`` and
    finalized block ``finalized``, under the RPC names substrate-interface 1.x
    signs with, on mainnet's genesis. ``asked`` records the block numbers whose
    hashes were read past the dial's genesis check."""

    connected = True

    def __init__(self, best: int, finalized: int):
        self.frames = queue.Queue()
        self.best, self.finalized = best, finalized
        self.asked: list[int] = []
        self.version = {"specName": "materios", "specVersion": 242, "transactionVersion": 6}
        self.metadata = gzip.decompress(SPEC_242_METADATA.read_bytes()).decode()

    def answer(self, method: str, params: list):
        if method == "chain_getBlockHash":
            number = params[0] if params else self.best
            if number == 0:
                return MAINNET_GENESIS
            self.asked.append(number)
            return _hash(number)
        if method == "chain_getFinalizedHead":
            return _hash(self.finalized)
        if method == "chain_getHeader":
            number = int(params[0], 16) if params and params[0] else self.best
            return {"parentHash": _hash(number - 1), "number": hex(number), "stateRoot": _hash(0),
                    "extrinsicsRoot": _hash(0), "digest": {"logs": []}}
        if method == "chain_getHead":
            return _hash(self.best)
        if method in ("chain_getRuntimeVersion", "state_getRuntimeVersion"):
            return self.version
        if method == "state_getMetadata":
            return self.metadata
        if method == "rpc_methods":
            return {"methods": ["state_getMetadata"]}
        if method == "system_accountNextIndex":
            return 7
        if method == "system_chain":
            return "Materios Test"
        if method in ("state_getStorage", "state_getStorageAt"):
            return None
        raise AssertionError(f"unexpected RPC {method}")

    def send(self, text):
        request = json.loads(text)
        result = self.answer(request["method"], request.get("params", []))
        self.frames.put(json.dumps({"jsonrpc": "2.0", "id": request["id"], "result": result}))

    def recv(self):
        return self.frames.get(timeout=5)

    def settimeout(self, timeout):
        self.timeout = timeout

    def close(self):
        self.connected = False


def _signed(network: str, best: int, finalized: int):
    """A remark signed by a client of ``network`` against ``Node(best,
    finalized)``, decoded, and the block numbers whose hashes it read."""
    node = Node(best, finalized)
    client = dialling_client(lambda: SubstrateInterface(websocket=node, auto_discover=False),
                             DaemonConfig(rpc_url="ws://test-rpc:9944", network=network))
    call = client.compose_call(call_module="System", call_function="remark", call_params={"remark": "0x00"})
    extrinsic = client.create_signed_extrinsic(call=call)
    decoder = client._write.si.runtime_config.create_scale_object(
        "Extrinsic", data=ScaleBytes(extrinsic.data.to_hex()), metadata=client._write.si.metadata)
    return decoder.decode(), node.asked


def test_a_preprod_extrinsic_is_immortal():
    decoded, asked = _signed("preprod", best=1000, finalized=998)
    assert decoded["era"] == "00"
    assert decoded["nonce"] == 7


def test_a_mainnet_extrinsic_is_mortal_from_the_finalized_head_while_finality_keeps_up():
    decoded, asked = _signed("mainnet", best=1000, finalized=995)
    assert decoded["era"] == (64, 995 % 64)
    assert 995 in asked, "the signature binds the hash of the era's first block"


def test_a_mainnet_extrinsic_is_mortal_from_the_best_blocks_parent_once_finality_lags():
    decoded, asked = _signed("mainnet", best=1000, finalized=990)
    assert decoded["era"] == (64, 999 % 64)
    assert 999 in asked


def test_signing_reads_the_era_on_the_node_the_submit_goes_to():
    client, write, read = including_client()
    client.config = DaemonConfig(network="mainnet")
    write.best, write.finalized = 1000, 997
    client.create_signed_extrinsic(call="remark")
    assert read.names() == []
    assert write.names() == ["get_block_header", "get_chain_finalised_head", "get_block_header",
                             "create_signed_extrinsic"]
    assert write.eras == [{"period": 64, "current": 997}]


def test_a_preprod_signature_reads_nothing_more_and_passes_no_era():
    client, write, _ = including_client()
    client.create_signed_extrinsic(call="remark")
    assert write.names() == ["create_signed_extrinsic"]
    assert write.eras == [None]


# --- committee admission ----------------------------------------------------


def _outsider(network: str, members=()):
    """A daemon of ``network`` whose signer is outside the committee, with 0 of a
    10-unit bond posted and MATRA to bond; its Discord messages land in ``sent``."""
    client, write, _ = including_client()
    client.get_committee_members = lambda: list(members)
    client.get_bond_requirement = lambda: 10
    client.get_attestor_bond = lambda address: 0
    client.get_free_balance = lambda address: 100
    client.refresh_backup_delay = lambda: None
    daemon = CertDaemon.__new__(CertDaemon)
    daemon.config = DaemonConfig(network=network)
    daemon.client = client
    daemon._chain_write_lock = asyncio.Lock()
    daemon._pending_lock = None
    daemon._concurrency_sem = None
    daemon.sent = []

    async def send_discord(message, level="info"):
        daemon.sent.append((level, message))

    daemon.send_discord = send_discord
    return daemon, write


def _calls(write) -> list:
    return [(call.module, call.function) for call in write.composed]


def test_a_preprod_outsider_bonds_for_roots_admission_and_never_joins():
    daemon, write = _outsider("preprod")
    asyncio.run(daemon._ensure_committee_membership())
    assert _calls(write) == [("OrinqReceipts", "bond")]


def test_a_mainnet_outsider_neither_bonds_nor_joins():
    daemon, write = _outsider("mainnet")
    asyncio.run(daemon._ensure_committee_membership())
    assert write.names() == []


@pytest.mark.parametrize("network", ["preprod", "mainnet"])
def test_an_outsider_says_once_that_it_waits_for_root_and_once_when_admitted(network):
    daemon, write = _outsider(network)
    address = daemon.client.keypair.ss58_address
    for _ in range(3):
        asyncio.run(daemon._ensure_committee_membership())
    waiting = [message for _, message in daemon.sent if "join_committee" in message]
    assert len(waiting) == 1 and address in waiting[0] and "Root" in waiting[0]

    daemon.client.get_committee_members = lambda: [address]
    asyncio.run(daemon._ensure_committee_membership())
    asyncio.run(daemon._ensure_committee_membership())
    admitted = [message for _, message in daemon.sent if "admitted" in message]
    assert len(admitted) == 1


def test_a_member_from_the_start_announces_nothing():
    daemon, write = _outsider("mainnet")
    daemon.client.get_committee_members = lambda: [daemon.client.keypair.ss58_address]
    asyncio.run(daemon._ensure_committee_membership())
    assert daemon.sent == [] and write.names() == []
