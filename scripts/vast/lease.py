"""Rent one Vast GPU, run one OLMo recovery method on it, retrieve the outputs, destroy the box.

    uv run python scripts/vast/lease.py plain        # or l2; one lease per method, can run in parallel
    uv run python scripts/vast/lease.py plain --attach   # resume following an existing lease

Steps (rent-gpu skill): smoke receipt -> offers (>= 5 hosts) -> rent -> exact-ID hard deadline (systemd) -> SSH ->
host check -> code/data push, `uv sync`, model download -> box watchdog + heartbeat -> run -> retrieve + sha256 -> destroy.
Adapted from character-constitutions scripts/train/rent.py (PI/OpenAI, Sol; PI/Claude).
"""
import argparse
import concurrent.futures
import hashlib
import json
from pathlib import Path
import shlex
import subprocess
import sys
import threading
import time
import urllib.parse
import urllib.request

ROOT = Path(__file__).resolve().parents[2]
REMOTE = '/workspace/rb'
IMAGE = 'pytorch/pytorch:2.8.0-cuda12.8-cudnn9-runtime'  # 4.3 GB; the project venv brings its own torch
MAX_RATE, MAX_HOURS, BUDGET = 1.6, 9.0, 25.0  # $/h cap; estimate ~5 h per method (no measured OLMo run yet), x1.5 plus setup
MODELS = {'allenai/Olmo-3-1025-7B': 'a81bae42db3975be1671e27b9c9a56da1a9f980f', 'allenai/Olmo-3-7B-Instruct': '6e5971d9eba42665f5bd5a0fcf047f299ce1dccc'}
PUSH = ['scripts', 'pyproject.toml', 'uv.lock', 'outputs/olmo/data/train.npy', 'outputs/olmo/data/targets.npy',
        'outputs/olmo/data/held.json', 'outputs/olmo/data/wikitext.json']


LEDGER = Path.home()/'.local/state/rent-gpu/vast_hosts.jsonl'  # one record per lease outcome, shared across projects (rent-gpu skill)


def ledger(**rec):
    LEDGER.parent.mkdir(parents=True, exist_ok=True)
    with LEDGER.open('a') as f: print(json.dumps({'time': time.strftime('%Y-%m-%dT%H:%M:%S'), 'project': ROOT.name, **rec}), file=f)


def host_record():
    """host_id -> (passes, fails, last outcome) from the ledger. A fail is a failed host check or a failed setup."""
    r = {}
    for l in LEDGER.read_text().splitlines() if LEDGER.exists() else []:
        e = json.loads(l)
        if e['outcome'] == 'unknown': continue
        p, f, _ = r.get(e['host_id'], (0, 0, None)); r[e['host_id']] = (p + (e['outcome'] == 'ok'), f + (e['outcome'] != 'ok'), e['outcome'])
    return r


def api(path, method='GET', body=None):
    key = (Path.home()/'.config/vastai/vast_api_key').read_text().strip()
    req = urllib.request.Request('https://console.vast.ai/api' + (path if path.startswith('/v1/') else '/v0' + path), data=json.dumps(body).encode() if body is not None else None,
                                 method=method, headers={'Authorization': 'Bearer ' + key, 'Content-Type': 'application/json'})
    for attempt in range(6):
        try:
            with urllib.request.urlopen(req, timeout=30) as f: return json.load(f)
        except urllib.error.HTTPError as e:
            if method != 'GET' or e.code not in {429, 500, 502, 503, 504} or attempt == 5:
                e.add_note(f'Vast {method} {path}: ' + e.read().decode(errors='replace').replace(key, '[REDACTED]')); raise
            time.sleep(min(120, 30 * 2**attempt))
        except urllib.error.URLError:
            if method == 'PUT' and path.startswith('/asks/') or attempt == 5: raise
            time.sleep(min(120, 30 * 2**attempt))


def offer_query(min_ram=79000):  # Blackwell RTX PRO 6000 (compute 12.0, 96 GB) or A100/H100 80 GB, as wassname asked
    return {'gpu_ram': {'gte': min_ram}, 'num_gpus': {'eq': 1}, 'rentable': {'eq': True}, 'verified': {'eq': True},
            'reliability2': {'gte': 0.95}, 'disk_space': {'gte': 150}, 'inet_down': {'gte': 500}, 'duration': {'gte': 1.0},
            'cuda_max_good': {'gte': 12.8}, 'order': [['dph_total', 'asc']], 'limit': 200}


class Lease:
    def __init__(self, method, lam_scale=1.0, max_targets=None, lr=1e-5, schedule='cosine'):
        self.lam_scale, self.max_targets, self.lr, self.schedule = lam_scale, max_targets, lr, schedule
        if method == 'full':  # run_full.py: full fine-tuning, ~75 GB + activations
            assert max_targets, 'full needs --max-targets (the cosine schedule ends there)'
            method_dir = f'full-lr{lr:g}' + ('-const' if schedule == 'constant' else '') + f'-{max_targets//10**6}M-shuf'
        else: method_dir = method + (f'-x{lam_scale:g}' if lam_scale != 1.0 else '') + (f'-{max_targets//10**6}M' if max_targets else '') + '-shuf'  # run_curve.SHUFFLE
        self.method, self.run_name, self.label = method, f'run-{method_dir}', f'rb-olmo-{method_dir}'
        self.out = ROOT/'outputs/olmo/lease'/method_dir; self.out.mkdir(parents=True, exist_ok=True)
        self.state_path = ROOT/'.local'/f'lease-{method_dir}.json'; self.state_path.parent.mkdir(exist_ok=True)
        self.state = json.loads(self.state_path.read_text()) if self.state_path.exists() else None
        self.stop = threading.Event()

    def log(self, s):
        line = f'{time.strftime("%H:%M:%S")} {s}'
        print(line, flush=True)
        with (self.out/'lease.log').open('a') as f: print(line, file=f)

    def save(self): self.state_path.write_text(json.dumps(self.state, indent=2)); (self.out/'lease.json').write_text(json.dumps(self.state, indent=2))

    @property
    def ssh(self):
        s = self.state
        return ['ssh', '-i', str(Path.home()/'.ssh/id_vast'), '-o', 'BatchMode=yes', '-o', 'ConnectTimeout=10', '-o', 'ServerAliveInterval=30',
                '-o', 'StrictHostKeyChecking=accept-new', '-o', f'UserKnownHostsFile={ROOT}/.local/known_hosts', '-p', str(s['ssh_port']), f'root@{s["ssh_host"]}']

    def remote(self, cmd, timeout=600, **kw):
        left = self.state['hard_destroy_epoch'] - time.time() - 120; assert left > 0, 'past the hard destroy deadline'
        return subprocess.run(self.ssh + [cmd], check=True, timeout=min(timeout, left), **kw)

    def rsync(self, *args, timeout=3600):
        for attempt in range(6):
            try:
                return subprocess.run(['rsync', '-a', '--partial', '-e', shlex.join(self.ssh[:-1]), *args], check=True,
                                      timeout=min(timeout, max(1, self.state['hard_destroy_epoch'] - time.time() - 120)))
            except subprocess.CalledProcessError as e:
                if e.returncode not in (12, 255) or attempt == 5: raise
                self.log(f'RSYNC RETRY {attempt+1} after exit {e.returncode}'); time.sleep(20)

    def host(self, path=''): return f'{self.ssh[-1]}:{path}'

    def rent(self):
        assert self.state is None, f'existing lease state {self.state_path}: use --attach or destroy first'
        code_time = max((ROOT/f'scripts/olmo/{f}').stat().st_mtime for f in ('run_curve.py', 'run_full.py'))
        assert any(f.stat().st_mtime > code_time for f in (ROOT/'outputs/olmo/smoke').glob(f'run-{self.method}*/scores.tsv')), 'run the CPU smoke of this method on the current code first'
        offers = api('/bundles/?q=' + urllib.parse.quote(json.dumps(offer_query(93000 if self.method == 'full' else 79000))))['offers']
        ok = [o for o in offers if o['dph_total'] <= MAX_RATE and o['inet_down_cost'] <= .01 and o['inet_up_cost'] <= .01
              and any(g in o['gpu_name'] for g in ('RTX PRO 6000', 'A100', 'H100', 'H200'))]
        hosts = {o['host_id'] for o in ok}
        self.log(f'{len(ok)} offers from {len(hosts)} hosts pass; cheapest: ' + '; '.join(f"{o['gpu_name']} ${o['dph_total']:.2f} host {o['host_id']}" for o in ok[:6]))
        assert len(hosts) >= 5, 'fewer than 5 hosts: widen the filter (rent-gpu)'
        rec = host_record(); excluded = {h for h, (p, f, last) in rec.items() if last != 'ok' or f > p}  # last lease failed, or fails more often than not
        # Hosts that worked before first, then datacenter hosts (hosting_type 1), then price.
        ok.sort(key=lambda o: (rec.get(o['host_id'], (0, 0, None))[0] == 0, o.get('hosting_type') != 1, o['dph_total']))
        acct = api('/users/current/'); auto = acct['autobill_amount'] if acct.get('has_billing') and not acct.get('billing_failed') else 0
        for offer in [o for o in ok if o['host_id'] not in excluded][:5]:  # listings go stale: a taken offer returns no_such_ask
            assert MAX_HOURS * offer['dph_total'] + 3 <= BUDGET, 'worst case exceeds this lease budget'
            assert acct['credit'] + auto >= MAX_HOURS * offer['dph_total'] + 3, f"Vast funds {acct['credit'] + auto:.2f} below worst case"
            started = time.time()
            try:
                created = api(f"/asks/{offer['id']}/", 'PUT', {'client_id': 'me', 'image': IMAGE, 'disk': 150, 'label': self.label, 'runtype': 'ssh_direct', 'cancel_unavail': True})
            except urllib.error.HTTPError as e:
                if 'no_such_ask' not in str(e.__notes__): raise
                self.log(f"offer {offer['id']} gone (no_such_ask); trying the next"); continue
            assert created['success'], created; break
        else:
            raise RuntimeError('first 5 passing offers all gone')
        (self.out/'quote.json').write_text(json.dumps({'offer': offer, 'credit': acct['credit'], 'autobill': auto}, indent=2))
        self.state = {'instance_id': created['new_contract'], 'host_id': offer['host_id'], 'gpu': offer['gpu_name'], 'created_epoch': started,
                      'hourly_rate': offer['dph_total'], 'hard_destroy_epoch': started + MAX_HOURS*3600, 'runner_deadline_epoch': started + (MAX_HOURS-0.5)*3600}
        self.save(); self.log(f"RENTED {self.state['instance_id']} {offer['gpu_name']} ${offer['dph_total']:.3f}/h host {offer['host_id']}")
        subprocess.run([sys.executable, ROOT/'scripts/vast/deadline.py', 'arm', '--state', self.state_path, '--out', self.out, '--label', self.label], check=True)

    def wait_ssh(self):
        t0 = time.time()
        while time.time() < t0 + 2700:
            inst = next(r for r in api('/v1/instances/')['instances'] if r['id'] == self.state['instance_id'])
            ports, rc = inst.get('ports') or {}, None
            if inst['actual_status'] == 'running':
                if ports.get('22/tcp'): self.state.update(ssh_host=inst['public_ipaddr'], ssh_port=ports['22/tcp'][0]['HostPort'])
                elif inst.get('ssh_host'): self.state.update(ssh_host=inst['ssh_host'], ssh_port=inst['ssh_port'])
                if 'ssh_host' in self.state:
                    self.save()
                    try:
                        p = subprocess.run(self.ssh + ['true'], timeout=20, capture_output=True, text=True); rc = (p.returncode, p.stderr.strip()[-120:])
                        if p.returncode == 0: return
                    except subprocess.TimeoutExpired: rc = 'timeout'
            self.log(f"WAIT SSH {int(time.time()-t0)}s status={inst['actual_status']} msg={str(inst.get('status_msg'))[:100]!r} port22={bool(ports.get('22/tcp'))} ssh={rc}")
            time.sleep(30)
        raise TimeoutError('SSH not ready in 45 min')

    def setup(self):
        chk = subprocess.run(self.ssh + ['MIN_FREE_GB=100 bash -s'], stdin=(ROOT/'scripts/vast/host_check.sh').open(), capture_output=True, text=True, timeout=600)
        (self.out/'host_check.txt').write_text(chk.stdout + chk.stderr); self.log('HOST CHECK\n' + chk.stdout[-800:])
        q = json.loads((self.out/'quote.json').read_text())['offer']
        self.lrec = dict(host_id=q['host_id'], machine_id=q['machine_id'], gpu=q['gpu_name'], dph=round(q['dph_total'], 3), geo=q.get('geolocation'),
                         hosting_type=q.get('hosting_type'), listed_inet_down=q.get('inet_down'), run=self.run_name,
                         check={l[6:].split(' = ')[0].strip(): l.split(' = ')[1].split(' (')[0] for l in chk.stdout.splitlines() if ' = ' in l and l[:4] in ('ok  ', 'FAIL')})
        if chk.returncode != 0:
            ledger(**self.lrec, outcome='host_check_fail'); raise RuntimeError('host check FAIL: host excluded via the ledger; destroy and rent again')
        self.remote(f'mkdir -p {REMOTE} && (command -v rsync && command -v tmux || (apt-get update -qq && apt-get install -y -qq rsync tmux)) >/dev/null', timeout=600)
        subprocess.run(['rsync', '-aR', '--partial', '-e', shlex.join(self.ssh[:-1]), *PUSH, self.host(REMOTE + '/')], cwd=ROOT, check=True, timeout=1800)
        self.remote(f'touch /workspace/heartbeat; tmux new-session -d -s watchdog "MAX_SILENT_H=1 bash {REMOTE}/scripts/vast/box_watchdog.sh > /workspace/watchdog.log 2>&1"', timeout=30)
        self.remote('sleep 8; grep -q "auth check GET: 200" /workspace/watchdog.log', timeout=60)
        fetch = f'from huggingface_hub import snapshot_download as s; [s(r, revision=v, max_workers=8) for r, v in {list(MODELS.items())!r}]'
        self.remote(f'cd {REMOTE} && pip install -q uv && for i in 1 2 3; do UV_EXCLUDE_NEWER="8 days" uv sync --locked --python 3.12 >> /workspace/setup.log 2>&1 && break; echo "uv sync retry $i" >> /workspace/setup.log; sleep 20; done && test -x .venv/bin/python '
                    f'&& HF_HOME=/workspace/hf .venv/bin/python -c {shlex.quote(fetch)} > /workspace/download.log 2>&1', timeout=3600)
        self.log('SETUP done: code, data, env and both models on the box')

    def start(self):
        cmd = f'cd {REMOTE} && HF_HOME=/workspace/hf HF_HUB_OFFLINE=1 TOKENIZERS_PARALLELISM=false .venv/bin/python -u ' + (
            f'scripts/olmo/run_full.py --lr {self.lr} --schedule {self.schedule} --max-targets {self.max_targets}' if self.method == 'full' else
            f'scripts/olmo/run_curve.py {self.method} --lam-scale {self.lam_scale}' + (f' --max-targets {self.max_targets}' if self.max_targets else ''))
        run = f'{REMOTE}/outputs/olmo/{self.run_name}'
        script = f'set +e; mkdir -p {run}; {cmd} >> {run}/job.log 2>&1; echo $? > {run}/job.exit'
        self.remote(f'rm -f {run}/job.exit; tmux new-session -d -s job ' + shlex.quote('bash -lc ' + shlex.quote(script)), timeout=30)
        self.log('STARTED ' + cmd)

    def heartbeat(self):
        while not self.stop.wait(60):
            try: self.remote('touch /workspace/heartbeat', timeout=20, stdout=subprocess.DEVNULL)
            except (subprocess.CalledProcessError, subprocess.TimeoutExpired) as e: self.log('HEARTBEAT TRANSPORT ' + repr(e))

    def follow(self):
        seen, fails = 0, 0
        while True:
            assert time.time() < self.state['runner_deadline_epoch'], 'runner deadline reached'
            try:
                run = f'{REMOTE}/outputs/olmo/{self.run_name}'
                r = self.remote(f'cat {run}/job.exit 2>/dev/null; echo ---; tail -n +{seen+1} {run}/run.md 2>/dev/null',
                                timeout=30, capture_output=True, text=True).stdout
                fails = 0
            except (subprocess.CalledProcessError, subprocess.TimeoutExpired):
                fails += 1; assert fails < 10, 'SSH unavailable for 10 checks'; self.stop.wait(60); continue
            code, new = r.split('---\n', 1)
            for line in new.splitlines():
                if line.strip(): self.log('RUN ' + line[:300])
            seen += len(new.splitlines())
            if code.strip():
                self.log(f'JOB EXIT {code.strip()}'); return int(code.strip())
            self.stop.wait(120)

    def retrieve(self):
        dest = ROOT/'outputs/olmo'
        manifest = json.loads(self.remote(f'cd {REMOTE}/outputs/olmo && python3 -c ' + shlex.quote(
            f'import hashlib,json,pathlib;print(json.dumps({{str(p):hashlib.sha256(p.read_bytes()).hexdigest() for d in ("{self.run_name}",) for p in pathlib.Path(d).rglob("*") if p.is_file()}}))'),
            timeout=600, capture_output=True, text=True).stdout)
        self.rsync(self.host(f'{REMOTE}/outputs/olmo/{self.run_name}/'), str(dest/self.run_name) + '/', timeout=3600)
        try: self.rsync(self.host(f'{REMOTE}/outputs/olmo/demo-cache.json'), str(dest) + '/', timeout=600)
        except subprocess.CalledProcessError: self.log('no demo cache on the box (job did not reach the demo)')
        for rel, d in manifest.items(): assert hashlib.sha256((dest/rel).read_bytes()).hexdigest() == d, f'sha mismatch {rel}'
        (self.out/'retrieval_verified.json').write_text(json.dumps({'epoch': time.time(), 'files': manifest}, indent=2))
        self.log(f'RETRIEVED {len(manifest)} files, sha256 verified')

    def destroy(self):
        live = [r for r in api('/v1/instances/')['instances'] if r['id'] == self.state['instance_id']]
        assert all(r['label'] == self.label for r in live), 'label mismatch: inspect before teardown'
        for r in live:
            assert api(f"/instances/{r['id']}/", 'DELETE', {})['success']
        assert all(x['id'] != self.state['instance_id'] for x in api('/v1/instances/')['instances']), 'destroy not confirmed'
        subprocess.run(['sudo', '-n', 'systemctl', 'disable', '--now', f"rb-vast-{self.state['instance_id']}-deadline.timer"], check=False)
        hours = (time.time() - self.state['created_epoch'])/3600
        (self.out/'closure.json').write_text(json.dumps({'instance_id': self.state['instance_id'], 'gpu': self.state['gpu'], 'hours': hours,
                                                         'gpu_usd_estimate': hours*self.state['hourly_rate']}, indent=2))
        self.log(f"DESTROYED {self.state['instance_id']} after {hours:.2f} h, ~${hours*self.state['hourly_rate']:.2f}")
        self.state_path.rename(self.state_path.with_name(f"{self.state_path.stem}-destroyed-{self.state['instance_id']}.json"))

    def stage(self, name):
        self.state.setdefault('stages', []).append(name); self.save()

    def run(self, attach):
        if not attach: self.rent()
        done = set(self.state.get('stages', []))  # --attach resumes after the last completed stage
        if 'setup' not in done: self.wait_ssh()
        pool = concurrent.futures.ThreadPoolExecutor(1); code = None
        try:
            if 'setup' not in done:
                try: self.setup()
                except Exception as e:
                    if hasattr(self, 'lrec') and 'host check FAIL' not in str(e): ledger(**self.lrec, outcome='setup_fail', error=repr(e)[:200])
                    raise
                self.stage('setup')
                if hasattr(self, 'lrec'): ledger(**self.lrec, outcome='ok')
            beat = pool.submit(self.heartbeat)
            if 'start' not in done: self.start(); self.stage('start')
            code = self.follow()
        finally:
            self.stop.set(); pool.shutdown(wait=True)
            try:
                if 'start' in self.state.get('stages', []): self.retrieve()  # nothing to retrieve before the job started (e.g. host check FAIL)
            except BaseException as e:
                (self.out/'retrieval_failure.json').write_text(json.dumps({'error': repr(e)}))
                api(f"/instances/{self.state['instance_id']}/", 'PUT', {'state': 'stopped'})
                self.log('RETRIEVAL FAILED: instance stopped, disk kept until the hard deadline'); raise
            self.destroy()
        assert code in (0, 3), f'job exit {code}: read outputs/olmo/job.log'


if __name__ == '__main__':
    cli = argparse.ArgumentParser(); cli.add_argument('method', choices=['plain', 'head', 'l2', 'l2loss', 'l2dec', 'l2full', 'full']); cli.add_argument('--attach', action='store_true'); cli.add_argument('--lam-scale', type=float, default=1.0); cli.add_argument('--max-targets', type=int, default=None)
    cli.add_argument('--lr', type=float, default=1e-5, help='full: peak LR'); cli.add_argument('--schedule', choices=['cosine', 'constant'], default='cosine')
    a = cli.parse_args(); Lease(a.method, a.lam_scale, a.max_targets, a.lr, a.schedule).run(a.attach)
