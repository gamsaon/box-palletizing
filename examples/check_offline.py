"""Run the public, hardware-free examples and verify both distribution archives."""
import argparse
import hashlib
import json
from pathlib import Path
import subprocess
import sys
import zipfile

ROOT = Path(__file__).resolve().parents[1]
GUIDES = ROOT / 'docs' / '통신'
TESTS = (
    'inspection_demo/test_local_transfer.py',
    'inspection_demo/test_transfer_preview.py',
    'pc_link/test_auto_supply.py',
    'pc_link/test_auto_station.py',
    'pc_link/test_pair_link.py',
    'pc_link/test_parcel_link.py',
    'pc_link/test_station.py',
    'pc_link/test_grid_link.py',
    'pc_link/test_process_signals.py',
)


def verify_archives():
    records = json.loads((GUIDES / 'verification.json').read_text(encoding='utf-8'))
    for name in ('parcel_link.zip', 'turntable_bridge.zip'):
        path = GUIDES / name
        if hashlib.sha256(path.read_bytes()).hexdigest() != records['archives_sha256'][name]:
            raise ValueError(f'Archive checksum mismatch: {name}')
        with zipfile.ZipFile(path) as bundle:
            entries = bundle.namelist()
            if len(entries) != len(set(entries)) or len(entries) != records['archive_check']['source_matches'][name]:
                raise ValueError(f'Unexpected member list: {name}')
            for entry in entries:
                if name == 'parcel_link.zip':
                    source = ROOT / entry
                elif entry == 'turntable_bridge/turntable.md':
                    source = GUIDES / 'turntable.md'
                else:
                    source = ROOT / 'ps_ws' / Path(entry).relative_to('turntable_bridge')
                if not source.resolve().is_relative_to(ROOT) or bundle.read(entry) != source.read_bytes():
                    raise ValueError(f'Archive differs from source: {entry}')
        print(f'{name}: {len(entries)} files matched', flush=True)


def run(script, *args):
    print(f'\n{script}', flush=True)
    subprocess.run([sys.executable, '-B', script, *args], cwd=ROOT, check=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--gui-test', action='store_true', help='Include offscreen PyQt5 tests')
    args = parser.parse_args()
    verify_archives()
    run('examples/pick_demo/run.py', '--test', *(['--gui-test'] if args.gui_test else []))
    run('inspection_demo/local_transfer.py')
    for script in TESTS:
        run(script)
    run('examples/cycle_summary.py')


if __name__ == '__main__':
    main()
