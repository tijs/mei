#!/usr/bin/env python3
"""Bounded macOS Release A/B smoke. Runs one private Mei at a time; never downloads a model.

This tests the HTTP contract, not token-ID identity, gain, or path activation.
The prompt and tool assertions target the staged Groot text-only fixture.
Use a new output directory for each run. Supply executables with their Metal resources.
"""
import argparse
import ctypes
import fcntl
import hashlib
import json
import os
from pathlib import Path
import shutil
import socket
import subprocess as sp
import threading
import time
import urllib.error
import urllib.request

FLAGS = ('VMLX_BOUNDED_KV_GROWTH', 'VMLX_QSA_SHORT_KEY_ONLY', 'VMLX_MOE_ROUTER_TAIL_S1')
ARMS = {'control': '000', 'off': '000', 'kv': '100', 'router': '001', 'qsa': '010', 'all': '111', 'ssd': '000'}
DEFAULT_ARMS = ('control', 'off', 'kv', 'router', 'qsa', 'all')


def write(path, obj):
    path.write_text(json.dumps(obj, indent=2, ensure_ascii=False) + '\n')


def sysctl(name):
    return sp.check_output(['sysctl', '-n', name], text=True).strip()


def gate():
    names = {Path(p.strip()).name for p in sp.check_output(['ps','-Ao','comm='], text=True).splitlines()}
    busy = names & {'mei','CoCore','inkling','swift-frontend','xctest','llama-server'}
    if busy or sysctl('kern.memorystatus_vm_pressure_level') != '1' or shutil.disk_usage('/private/tmp').free < 55 * 2**30:
        raise RuntimeError(f'Host not admitted: {busy=}; verify pressure and free SSD space')


def digest(path):
    h = hashlib.sha256()
    with path.open('rb') as f:
        for data in iter(lambda: f.read(1 << 20), b''):
            h.update(data)
    return h.hexdigest()


class Usage(ctypes.Structure):
    # Darwin rusage_info_v0 from sys/resource.h, including process lifetime.
    _fields_ = [('uuid', ctypes.c_uint8 * 16)] + [(n, ctypes.c_uint64) for n in
        'user system pkg_wakeups interrupts pageins wired resident footprint start exit'.split()]


def monitor(proc, path, done):
    usage = Usage()
    api = ctypes.CDLL('/usr/lib/libproc.dylib').proc_pid_rusage
    warnings = 0
    with path.open('w', buffering=1) as log:
        while not done.is_set() and proc.poll() is None:
            pressure = int(sysctl('kern.memorystatus_vm_pressure_level'))
            footprint = usage.footprint if api(proc.pid, 0, ctypes.byref(usage)) == 0 else None
            log.write(json.dumps(dict(t=time.time(), footprint=footprint, pressure=pressure,
                                      swap=sysctl('vm.swapusage'))) + '\n')
            warnings = warnings + 1 if pressure != 1 else 0
            if pressure >= 4 or warnings >= 5:
                proc.terminate()
                return
            done.wait(1)


def arm(args, name, flags):
    gate()
    out = args.output / name
    out.mkdir()
    spill = out / 'spill'; spill.mkdir()
    binary = args.control if name == 'control' else args.candidate
    with socket.socket() as sock:
        sock.bind(('127.0.0.1', 0)); port = sock.getsockname()[1]
    url = f'http://127.0.0.1:{port}'
    # Strip inherited experiment flags rather than silently benchmarking another configuration.
    env = {k:v for k,v in os.environ.items() if not k.startswith(('MEI_', 'VMLX_', 'MLX_', 'VMLINUX_'))}
    switches = dict(zip(FLAGS, flags))
    switches['VMLX_DISK_CACHE_FAST_READ'] = '1' if name == 'ssd' else '0'
    env.update(switches)
    cmd = [str(binary), '--model-dir', str(args.model), '--served-model-id', 'ab', '--host', '127.0.0.1',
           '--port', str(port), '--context-cap', '2048', '--prefill-step-size', '128', '--enable-thinking', 'false',
           '--cache-mode', 'disk', '--kv-cache-dir', str(out/'cache'), '--kv-spill-dir', str(spill),
           '--cache-limit-bytes', '268435456', '--log-requests', 'true', '--request-log', str(out/'requests.jsonl')]
    write(out/'launch.json', dict(cmd=cmd, switches=switches, binary_sha256=digest(binary),
                                  metal_sha256=digest(binary.with_name('mlx.metallib')),
                                  config_sha256=digest(args.model/'config.json')))
    def request(path, body=None):
        data = json.dumps(body).encode() if body is not None else None
        req = urllib.request.Request(url+path, data, {'Content-Type':'application/json'})
        return urllib.request.urlopen(req, timeout=120)

    result = {}
    with (out/'server.log').open('w') as log:
        proc = sp.Popen(cmd, env=env, stdout=log, stderr=sp.STDOUT)
        done = threading.Event()
        guard = threading.Thread(target=monitor,args=(proc,out/'memory.jsonl',done)); guard.start()
        try:
            deadline = time.monotonic() + 180
            while True:
                if proc.poll() is not None or time.monotonic() >= deadline:
                    raise RuntimeError(f'{name}: startup failed; see {out}')
                try:
                    with request('/v1/models') as r:
                        if json.load(r)['data'][0]['id'] == 'ab': break
                except (OSError, ValueError): pass
                time.sleep(.5)
            with request('/v1/mei/status') as r: write(out/'before.json',json.load(r))
            def chat(label, messages, stream=False, tools=None):
                body = dict(model='ab', temperature=0, seed=17, max_tokens=48, messages=messages, stream=stream)
                if stream: body['stream_options'] = {'include_usage': True}
                if tools: body['tools'] = tools
                write(out/f'{label}-request.json', body)
                start=time.monotonic(); first=None
                with request('/v1/chat/completions',body) as r:
                    if stream:
                        chunks=[]; parts=[]; reasoning=[]; finish=None; usage=None; complete=False
                        for line in r:
                            if not line.startswith(b'data:'): continue
                            payload=line[5:].strip()
                            if payload == b'[DONE]': complete=True; break
                            d=json.loads(payload); chunks.append(d)
                            if d.get('usage'): usage=d['usage']
                            for choice in d.get('choices',[]):
                                delta=choice['delta']; parts.append(delta.get('content') or '')
                                reasoning.append(delta.get('reasoning_content') or '')
                                if first is None and (parts[-1] or reasoning[-1]): first=time.monotonic()-start
                                finish=choice.get('finish_reason') or finish
                        write(out/f'{label}-response.json',chunks)
                        if not complete: raise RuntimeError('missing SSE terminator')
                        message={'content': ''.join(parts), 'reasoning_content': ''.join(reasoning)}
                    else:
                        d=json.load(r); write(out/f'{label}-response.json',d)
                        c=d['choices'][0]; message=c['message']; finish=c['finish_reason']; usage=d['usage']
                result[label]=dict(content=message.get('content') or '', reasoning=message.get('reasoning_content') or '',
                    tools=[t['function'] for t in (message.get('tool_calls') or [])], finish=finish,
                    counts=[usage[k] for k in ('prompt_tokens','completion_tokens')])
                cached = usage.get('prompt_tokens_details', {}).get('cached_tokens', 0)
                write(out/f'{label}-timing.json', dict(wall_s=time.monotonic()-start, first_delta_s=first, cached_tokens=cached))
                if (label == 'cold' and cached != 0) or (label == 'warm' and cached <= 0):
                    raise RuntimeError(f'{name}: unexpected {label} cache reuse: {cached} tokens')
                return result[label]
            user=lambda text: {'role':'user','content':text}
            messages=[user('Read this list. '+('The item is brass. '*120)+'The last item is copper. What is the last item? Answer with only its name.')]
            cold=chat('cold',messages); warm=chat('warm',messages,True)
            if cold != warm or 'copper' not in cold['content'].lower() or cold['finish'] != 'stop':
                raise RuntimeError(f'{name}: cold/warm HTTP result or answer mismatch: {cold}, {warm}')
            chat('followup', messages+[{'role':'assistant','content':cold['content']},user('What material were the earlier items? One word.')])
            tool=chat('tool',[user('Use the lookup tool for the city Delft.')],tools=[{'type':'function','function':{
                'name':'lookup','description':'Look up a city','parameters':{'type':'object','properties':{'city':{'type':'string'}},'required':['city']}}}])
            if tool['finish'] != 'tool_calls' or len(tool['tools']) != 1 or tool['tools'][0]['name'] != 'lookup' or json.loads(tool['tools'][0]['arguments']) != {'city':'Delft'}:
                raise RuntimeError(f'{name}: incorrect tool response: {tool}')
            try:
                with request('/v1/chat/completions',dict(model='ab',messages=[user('hello '*2200)],max_tokens=8)): pass
            except urllib.error.HTTPError as error:
                result['cap']=[error.code,json.load(error)['error']['code']]
            if result.get('cap') != [400,'context_length_exceeded']: raise RuntimeError(f'{name}: cap gate {result.get("cap")}')
            with request('/v1/mei/status') as r: prior=json.load(r)['scheduler']
            with request('/v1/chat/completions',dict(model='ab',stream=True,temperature=0,
                    messages=[user('List the integers from one to five hundred, one per line.')],max_tokens=512)) as r:
                for line in r:
                    if line.startswith(b'data:') and line[5:].strip() != b'[DONE]':
                        choices=json.loads(line[5:]).get('choices',[])
                        if choices and choices[0].get('delta',{}).get('content'): break
            deadline=time.monotonic()+15
            while True:
                with request('/v1/mei/status') as r: status=json.load(r)
                sched=status['scheduler']
                if sched['cancelledActive'] > prior['cancelledActive'] and not sched['running']: break
                if time.monotonic() > deadline: raise RuntimeError(f'{name}: disconnect did not release slot')
                time.sleep(.2)
            result['cancel']='released'
            write(out/'after.json',status)
        finally:
            write(out/'outcomes.json',result)
            if proc.poll() is None: proc.terminate()
            try: proc.wait(timeout=10)
            except sp.TimeoutExpired: proc.kill(); proc.wait()
            done.set(); guard.join()
    return result


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    for key in ('control','candidate','model','output'): parser.add_argument('--'+key,type=lambda p:Path(p).resolve(),required=True)
    parser.add_argument('--arms', nargs='+', choices=tuple(ARMS), default=DEFAULT_ARMS,
                        help='Ordered arms to run; control must come first')
    args=parser.parse_args()
    if args.arms[0] != 'control' or len(set(args.arms)) != len(args.arms):
        parser.error('choose distinct arms starting with control')
    args.output.mkdir(parents=True,exist_ok=False)
    lock=os.open(f'/private/tmp/mei-frontier-host-{os.getuid()}.lock',os.O_CREAT|os.O_NOFOLLOW|os.O_RDWR,0o600)
    try:
        fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
        reference=None
        for name in args.arms:
            actual=arm(args,name,ARMS[name])
            if reference is None: reference=actual
            if actual != reference: raise RuntimeError(f'{name} differs from control; inspect outcomes.json')
            print(f'{name}: passed HTTP smoke',flush=True)
    finally: os.close(lock)

if __name__ == '__main__': main()
