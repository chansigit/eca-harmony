"""Tables (Markdown) from the JSON lines of bench_gpu.py and capacity.py.

    python summarize.py <results dir>      # reads bench.jsonl and capacity.jsonl there, writes summary.md
"""
import json
import os
import sys

import numpy as np

METHODS = ('ours', 'ours_matched', 'rsc', 'rsc_bf16')
NAMES = dict(ours='eca (GPU)', ours_matched='eca, rsc settings', rsc='rapids-singlecell', rsc_bf16='rsc bfloat16')


def read(path):
    if not os.path.exists(path):
        return []
    return [json.loads(l) for l in open(path) if l.startswith('{')]


def order(d):
    return (1, float(d[3:])) if d.startswith('syn') else (0, d)


def main(res):
    rows = read(os.path.join(res, 'bench.jsonl'))
    lines = []
    if os.path.exists(os.path.join(res, 'env.json')):
        env = json.load(open(os.path.join(res, 'env.json')))
        lines += ['## Environment', '', '```', json.dumps(env, indent=1), '```', '']
    if rows:
        present = [m for m in METHODS if any(r['method'] == m for r in rows)]
        lines += ['## Time (best of the calls after the first; over the rounds), GPU memory above the input, metrics', '',
                  '| dataset | cells | ' + ' | '.join(NAMES[m] for m in present) + ' | rsc / eca |',
                  '|---|---|' + '---|' * len(present) + '---|']
        for d in sorted({r['dataset'] for r in rows}, key=order):
            cells, cols, best = None, [], {}
            for m in present:
                rs = [r for r in rows if r['dataset'] == d and r['method'] == m]
                ok = [r for r in rs if 'best_ms' in r]
                cells = cells or (rs[0]['cells'] if rs else None)
                if ok:
                    best[m] = min(r['best_ms'] for r in ok)
                    mem = max(r['extra_peak_mib'] for r in ok)
                    cols.append(f"{best[m]:.1f} ms, {mem:,} MiB")
                else:
                    cols.append(rs[0].get('error', 'failed')[:40] if rs else '')
            ratio = f"{best['rsc'] / best['ours']:.1f}" if 'rsc' in best and 'ours' in best else ''
            lines.append(f"| {d} | {cells:,} | " + ' | '.join(cols) + f' | {ratio} |')
        lines += ['', '| dataset | ' + ' | '.join(NAMES[m] for m in present) + ' |', '|---|' + '---|' * len(present)]
        for d in sorted({r['dataset'] for r in rows}, key=order):
            cols = []
            for m in present:
                ok = [r['metrics'] for r in rows if r['dataset'] == d and r['method'] == m and 'metrics' in r]
                cols.append(' / '.join(f'{v:.3f}' for v in np.mean(ok, 0)) if ok else '')
            lines.append(f'| {d} | ' + ' | '.join(cols) + ' |')
        lines.append('')
    cap = read(os.path.join(res, 'capacity.jsonl'))
    if cap:
        lines += ['## Capacity (eca, in place on the GPU)', '',
                  '| cells | input | first call | later calls | peak in use (input included) | metrics before -> after |',
                  '|---|---|---|---|---|---|']
        for r in sorted(cap, key=lambda r: r['cells']):
            if 'error' in r:
                lines.append(f"| {r['cells']:,} | {r['input_gib']} GiB | {r['error']} | | | |")
            else:
                lines.append(f"| {r['cells']:,} | {r['input_gib']} GiB | {r['first_s']} s | {r['best_later_s']} s | "
                             f"{r['peak_gib']} GiB of {r['device_gib']} | {r['before']} -> {r['after']} |")
    open(os.path.join(res, 'summary.md'), 'w').write('\n'.join(lines) + '\n')
    print('\n'.join(lines))


if __name__ == '__main__':
    main(sys.argv[1])
