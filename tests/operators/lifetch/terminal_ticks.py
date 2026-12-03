#!/usr/bin/env python3
# SPDX-License-Identifier: Apache-2.0
"""Print the existing four-AIV terminal stamps from a zero-window diagnose run."""
import argparse
import json
from pathlib import Path


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('run', type=Path)
    args = parser.parse_args()
    paths = sorted(args.run.rglob('detail_samples.json'))
    if not paths:
        parser.error('no detail_samples.json found. Run diagnose --level 2 or 3.')

    found = False
    for path in paths:
        for row in json.loads(path.read_text()):
            details = row.get('streaming_cycles')
            if not details or 'terminal_timeline' not in details[0]:
                continue
            head = details[0]
            if head['prefetch_services'] or head['prefetch_bandwidth']['entries']:
                parser.error(f'{path} contains intermediate prefetch activity')
            timeline = head['terminal_timeline']
            cores = timeline['cores']
            origin = min(c['stages'][0]['start_cycles'] for c in cores)
            end = max(c['stages'][-1]['end_cycles'] for c in cores)
            found = True
            print(f"round={row['source_round']} replay={row['round']} "
                  f"terminal_span={end-origin} ticks aivs={len(cores)} prefetch=0 "
                  f"final_reads={head['final_get_bandwidth']['entries']}")
            for core in cores:
                print(f"  AIV {core['block']} {core['role']}")
                for stage in core['stages']:
                    start, stop = (stage[f'{key}_cycles']-origin for key in ('start', 'end'))
                    print(f"    {stage['name']:26} {start:8} -> {stop:8}  {stop-start:8} ticks")
                if core.get('phase_ticks'):
                    print('    subphases: ' + ' '.join(
                        f'{name}={ticks}' for name, ticks in core['phase_ticks'].items()))
    if not found:
        parser.error('no four-AIV terminal traces found')


if __name__ == '__main__':
    main()
