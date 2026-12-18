# SPDX-License-Identifier: Apache-2.0
"""Isolated, local-only demo from an unpacked SparkLive ARM64 distribution."""
from __future__ import annotations

import hashlib
import json
import os
from pathlib import Path
import platform
import shlex
import shutil
import signal
import socket
import subprocess
import sys
import time
import urllib.request

ROOT = Path(__file__).resolve().parents[1]
DIST = ROOT / 'release'
ENGINE = DIST / 'engine'
LITE = DIST / 'lite'
MIRA = DIST / 'mira-avatar'
IMAGE = 'enntity-lite-workspace:0.4.1'
MODEL_LOCK = json.loads((ROOT / 'deploy/mira-models.json').read_text())
LOCAL = '127.0.0.1'


def register(sub):
    p = sub.add_parser('demo', help='Run the downloadable Mira and Runtime Lite preview on an ARM64 Spark')
    p.add_argument('action', choices=('setup', 'run', 'verify'))
    p.add_argument('--tools', action='store_true', help='Enable local image generation, web requests and Docker project tools')
    p.add_argument('--data', type=Path, default=ROOT / '.mira-demo', help='Private demo data, Python environment and model cache')
    p.add_argument('--packs', type=Path, help='Read an existing verified model cache instead of downloading')
    p.add_argument('--port', type=int, default=8790)
    p.add_argument('--engine-port', type=int, default=8791)
    p.set_defaults(func=main)


def require(ok, message):
    if not ok:
        raise SystemExit(message)


def digest(path):
    with path.open('rb') as f:
        return hashlib.file_digest(f, 'sha256').hexdigest()


def check_release():
    sums = DIST / 'SHA256SUMS'
    require(sums.is_file(), 'Use the complete Linux ARM64 demo archive from https://github.com/Enntity/sparklive/releases/tag/v0.5.0-rc.1')
    for line in sums.read_text().splitlines():
        expected, name = line.split('  ', 1)
        p = DIST / name
        require(p.is_file() and digest(p) == expected, f'Damaged or incomplete release file: {name}')
    require(json.loads((LITE / 'package.json').read_text())['version'] == '0.5.0-rc.1', 'Incorrect Lite version')
    lock = json.loads((ROOT / 'bridge/core.lock.json').read_text())
    core = LITE / 'packages/runtime-core'
    require(all(digest(core / name) == sha for name, sha in lock['files'].items()),
            'This SparkLive build requires the matching Runtime core')


def check_pack(folder, spec, *, full):
    manifest = folder / 'sparkle.json'
    require(manifest.is_file() and digest(manifest) == spec['manifest_sha256'],
            f'Missing or different model in {folder}. Run demo setup with an empty cache.')
    for name, entry in json.loads(manifest.read_text())['files'].items():
        p = folder / name
        require(p.is_file() and p.stat().st_size == entry['bytes'], f'Missing or incomplete model file: {p}')
        if full:
            require(digest(p) == entry['sha256'], f'Model checksum mismatch: {p}')


def write_bundle(path, packs):
    dirs = {name: str(packs / spec['folder']) for name, spec in MODEL_LOCK.items()}
    bundle = dict(schema='glitter.bundle.v1', name='sparklive-mira-demo', profile='rtx-96g',
                  sparkles=[dirs[key] for key in ('drama3', 'flashhead', 'parakeet', 'qwen4')],
                  on_demand_sparkles=[dirs['qwen-image']])
    path.write_text(json.dumps(bundle, indent=2) + '\n')


def environment(data, tools, node):
    # Only pass dependencies needed by the local processes. The demo carries no provider keys.
    env = {key: os.environ[key] for key in ('HOME', 'PATH', 'LANG', 'LD_LIBRARY_PATH', 'XDG_RUNTIME_DIR')
           if key in os.environ}
    env.update(
        GLITTER_SPARKLE_PATH=str(ENGINE / 'sparkles'), GLITTER_LIVE_KEEP_WARM='1',
        GLITTER_SPARKQWEN_LIVE_GRAPHS=os.environ.get('GLITTER_SPARKQWEN_LIVE_GRAPHS', '1'),
        SPARKLIVE_STATE_DIR=str(data / 'state'), SPARKLIVE_PACKS_DIR=str(data / 'state/avatars'),
        SPARKLIVE_BANKS_DIR=str(data / 'assets/banks'), SPARKLIVE_ASSETS_DIR=str(data / 'assets'),
        SPARKLIVE_LITE_CMD=shlex.join([node, str(LITE / 'src/cli.js'), 'acp']),
        SPARKLIVE_LITE_AVATAR='mira', SPARKLIVE_LITE_DELIVERY='autonomic', SPARKLIVE_ENABLE_WEBRTC='0',
        SPARKLIVE_TURN_DETECTOR='hybrid_vad', SPARKLIVE_CONVERSATIONAL='1', SPARKLIVE_FIRST_CLAUSE_CHARS='28',
        SPARKLIVE_VAD_EAGER_MS='80', SPARKLIVE_VAD_COMMIT_MS='520', SPARKLIVE_MAX_HISTORY_FRAMES='80',
        SPARKLIVE_ANCHORED_CFG='1.0', SPARKLIVE_IMMEDIATE_SPEECH='1',
        LITE_MEMORY=str(data / 'state/lite/notes.sqlite'),
    )
    if tools:
        env.update(LITE_TOOLS='1', LITE_IMAGES='1', LITE_WORKSPACE_IMAGE=IMAGE)
    return env


def init_state(data):
    from bridge.minds import MindStore
    from studio.builder import adopt_shipped_avatars
    state = data / 'state'
    (state / 'lite').mkdir(parents=True, exist_ok=True, mode=0o700)
    (data / 'assets/scene_cache').mkdir(parents=True, exist_ok=True)
    banks = data / 'assets/banks'
    banks.mkdir(parents=True, exist_ok=True)
    dest = state / 'avatars/mira-avatar'
    if not dest.exists():
        shutil.copytree(MIRA, dest)
    from gateway.pack_sync import compute_pack_digest
    from bridge.call_contract import Registry
    records = Registry(state)
    if 'mira' not in records.bound:
        require(compute_pack_digest(dest) == compute_pack_digest(MIRA), 'Unverified existing avatar pack')
        records.enroll('mira', 'lite', 'mira', shlex.split(os.environ['SPARKLIVE_LITE_CMD']),
                       digest=compute_pack_digest(dest)[0])
    store = MindStore(state, avatars_root=dest.parent)
    require(store.registry.bound['mira'].kind == 'lite', 'Incompatible runtime installation')
    store.binding_for('mira', {'mode': 'runtime'})
    adopt_shipped_avatars(dest.parent, banks)
    if not store.get('mira'):
        store.put('mira', {'name': 'Mira', 'brain': {'mode': 'runtime'}})
    brain = store.get('mira')['brain']
    require(brain['mode'] == 'runtime' and not brain.get('runtime_url'),
            'This data folder already uses a different mind. Choose a fresh --data folder.')


def wait_ready(proc, port, timeout):
    deadline = time.monotonic() + timeout
    while time.monotonic() < deadline:
        require(proc.poll() is None, f'Process on port {port} exited. Check the startup output.')
        try:
            with urllib.request.urlopen(f'http://{LOCAL}:{port}/health', timeout=2) as r:
                return json.load(r)
        except (OSError, ValueError):
            time.sleep(.5)
    raise SystemExit(f'No health response on {port} within {timeout} seconds')


def activate(port):
    # The call socket binds its tool grant to the current mind at connect time.
    # Register the starter with a cold engine before the first browser connects.
    def request(path, payload=None):
        req = urllib.request.Request(f'http://{LOCAL}:{port}/v1/{path}',
                                     data=None if payload is None else json.dumps(payload).encode(),
                                     headers={'Content-Type': 'application/json'})
        with urllib.request.urlopen(req, timeout=60) as reply:
            return json.load(reply)

    request('live/switch', {'entity': 'mira', 'mood': 'warm'})
    warm = request('bridge/warm', {})
    config = request('bridge/config')['config']
    require(warm.get('entity') == 'mira' and warm.get('warmed_voice'), 'Could not activate Mira and warm her voice')
    require(config.get('active_adapter') == 'enntity-runtime-lite', 'Runtime Lite did not activate')
    clips = config.get('presentation', {}).get('avatar', {}).get('gestures', [])
    require({'lookup-phone', 'lookup-scroll'}.issubset(clips), 'Missing phone gestures')
    registers = (config.get('voice_delivery') or {}).get('registers', [])
    require({'playful', 'excited', 'curious', 'soft', 'thoughtful'}.issubset(registers),
            'Missing calibrated voice references')


def run(args, data, env, python):
    for port in (args.engine_port, args.port):
        with socket.socket() as s:
            s.setsockopt(socket.SOL_SOCKET, socket.SO_REUSEADDR, 1)
            s.bind((LOCAL, port))
    require(args.port != args.engine_port, 'Use separate gateway and engine ports')
    children = []
    signal.signal(signal.SIGTERM, lambda *_: sys.exit(0))
    try:
        children.append(subprocess.Popen([
            ENGINE / 'glitter', 'serve-presence', '--bundle', data / 'bundle.json',
            '--host', LOCAL, '--port', str(args.engine_port), '--headroom-gib', '0.5',
            '--scene-cache', data / 'assets/scene_cache'], env=env, cwd=data))
        health = wait_ready(children[0], args.engine_port, 420)
        require(health.get('capabilities', {}).get('scorer_backend') == 'qwen4-bank2', 'Q4 Bank 2 unavailable')
        children.append(subprocess.Popen([
            python, ROOT / 'gateway/webrtc_gateway.py', '--host', LOCAL, '--port', str(args.port),
            '--engine-url', f'http://{LOCAL}:{args.engine_port}', '--web-root', ROOT / 'web'], env=env, cwd=ROOT))
        wait_ready(children[1], args.port, 45)
        activate(args.port)
        print(f'Open http://{LOCAL}:{args.port}/ and call Mira. Press Ctrl-C to stop.', flush=True)
        while all(p.poll() is None for p in children):
            time.sleep(.5)
        raise SystemExit('A demo process exited. Check the startup output.')
    except KeyboardInterrupt:
        pass
    finally:
        for p in reversed(children):
            if p.poll() is None:
                p.terminate()
                try:
                    p.wait(timeout=15)
                except subprocess.TimeoutExpired:
                    p.kill()
                    p.wait()


def main(args):
    os.umask(0o077)
    require(sys.version_info >= (3, 11), 'Use Python 3.12 on Ubuntu 24.04')
    check_release()
    data = args.data.resolve()
    packs = args.packs.resolve() if args.packs else data / 'packs'
    setup = args.action == 'setup'
    if args.action == 'verify':
        for spec in MODEL_LOCK.values():
            check_pack(packs / spec['folder'], spec, full=True)
        print('Release and all five model packs passed verification.')
        return 0
    require(sys.platform == 'linux' and platform.machine() == 'aarch64', 'This demo needs Linux ARM64 and Spark SM121')
    node = shutil.which('node')
    require(node and subprocess.call([node, '-e', 'const [a,b]=process.versions.node.split(".").map(Number);process.exit(a>22||a===22&&b>=13?0:1)']) == 0,
            'Install Node.js 22.13 or newer')
    for name in ['curl'] + (['docker'] if args.tools else []):
        require(shutil.which(name), f'Install {name} first')
    data.mkdir(mode=0o700, parents=True, exist_ok=True)
    python = data / 'env/bin/python'
    env = environment(data, args.tools, node)
    # With no arguments, install only lists the packaged model catalog.
    subprocess.run([ENGINE / 'glitter', 'install'], check=True, env=env, stdout=subprocess.DEVNULL)
    import ctypes
    try:
        ctypes.CDLL('libnvinfer.so.10')
        ctypes.CDLL('libcudart.so.13')
    except OSError as err:
        raise SystemExit(f'Check CUDA 13 and TensorRT 10.13 in LD_LIBRARY_PATH. {err}') from err
    if setup:
        subprocess.run([sys.executable, '-m', 'venv', data / 'env'], check=True)
        subprocess.run([python, '-m', 'pip', 'install', '--only-binary=:all:', '-r', ROOT / 'deploy/mira-requirements.txt'], check=True)
    require(python.is_file(), 'Run demo setup first')
    if args.tools:
        if setup:
            subprocess.run(['docker', 'build', '-t', IMAGE, LITE / 'sandbox'], check=True, env=env)
        subprocess.run(['docker', 'image', 'inspect', IMAGE], check=True, stdout=subprocess.DEVNULL, env=env)
    for name, spec in MODEL_LOCK.items():
        print(f'Checking {name}', flush=True)
        if setup and not args.packs:
            subprocess.run([ENGINE / 'glitter', 'install', spec['source'], '--dir', packs], env=env, check=True)
        check_pack(packs / spec['folder'], spec, full=bool(setup and args.packs))
    if setup:
        subprocess.run([python, '-c', 'from deploy.mira_demo import init_state,Path;import sys;init_state(Path(sys.argv[1]))',
                        data], check=True, env=env, cwd=ROOT)
        print('Ready. Run ./bin/sparklive demo run with the same options.')
    else:
        require((data / 'state/runtime-identities/mira.pin').is_file() and
                (data / 'state/avatars/mira-avatar').is_dir(), 'Run demo setup first')
        write_bundle(data / 'bundle.json', packs)
        run(args, data, env, python)
    return 0
