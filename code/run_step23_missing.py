"""跑 step23 缺失的 release。已存在的跳过。"""
import subprocess, sys, os
from pathlib import Path

REV = Path(r'd:\TanHuangWork\HBN2\results\revision0922')
REV.mkdir(exist_ok=True)

TASKS = [
    ('seq8', [4, 7, 8, 9]),   # 285 remaining
    ('seq6', [4, 5, 6, 7, 8, 9]),  # 309 remaining
]

total_ok, total_fail = 0, 0
for seq_label, releases in TASKS:
    for rel in releases:
        out = REV / f'eyes_stratified_mss_{seq_label}_R{rel}.csv'
        if out.exists():
            print(f'✓ {seq_label} R{rel}  已完成，跳过')
            total_ok += 1
            continue
        cmd = [sys.executable, 'step23_eyes_open_closed.py',
               '--seq', seq_label, '--from-raw', '--release', str(rel), '--jobs', '8']
        print(f'▶ {seq_label} R{rel}  running...', flush=True)
        proc = subprocess.run(cmd, cwd=str(Path(__file__).parent),
                              capture_output=True, text=True)
        if proc.returncode != 0:
            print(f'  ✗ FAILED (rc={proc.returncode})')
            print(proc.stderr[-500:])
            total_fail += 1
            continue
        default = REV / f'eyes_stratified_mss_{seq_label}.csv'
        if default.exists():
            # 先删目标避免 Windows FileExistsError（多进程/残留）
            if out.exists():
                out.unlink()
            import shutil
            shutil.copy2(default, out)
            default.unlink()
            sum_default = REV / f'eyes_stratified_summary_{seq_label}.csv'
            if sum_default.exists():
                sum_target = REV / f'eyes_stratified_summary_{seq_label}_R{rel}.csv'
                if sum_target.exists():
                    sum_target.unlink()
                shutil.copy2(sum_default, sum_target)
                sum_default.unlink()
            print(f'  ✓ ok')
            total_ok += 1
        else:
            print(f'  ? no output found')
            total_fail += 1
print(f'\n总计: ok={total_ok}  fail={total_fail}')
