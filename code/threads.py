# -*- coding: utf-8 -*-
r"""threads.py — 统一 BLAS 线程策略

本项目所有稠密线性代数都在 128×128 量级的小矩阵上进行（SPD 协方差、
广义特征值、批量 eigh）。在如此规模下，OpenBLAS/MKL 的多线程同步开销
**大于**计算本身：实测 380 对 128×128 广义特征值求解

    MKL 16 线程   8.26 s
    单线程        0.75 s   （11× 加速）

因此本模块在导入时把 BLAS 线程数统一限制为 1；并行度改由外层的
ThreadPoolExecutor / ProcessPool 在「矩阵之间」提供（矩阵间无依赖，
并行效率高且无线程同步竞争）。

用法：在任何使用 numpy/scipy 之前 `import threads`（或直接 `import threads`
即可，它自己会 import numpy 并施加限制）。
"""
from __future__ import annotations

import numpy  # noqa: F401  — 必须先加载，使 BLAS 库进入进程，限制才能生效

try:
    from threadpoolctl import threadpool_limits
except ImportError:  # pragma: no cover
    threadpool_limits = None

BLAS_THREADS = 1

_controller = None
if threadpool_limits is not None:
    # 构造即生效（不进入 with 块），进程内持续生效
    _controller = threadpool_limits(limits=BLAS_THREADS, user_api="blas")
    _controller.__enter__()


def blas_threads() -> int:
    """返回当前生效的 BLAS 线程数（用于自检）。"""
    try:
        from threadpoolctl import threadpool_info
        for info in threadpool_info():
            if info.get("user_api") == "blas":
                return int(info.get("num_threads", -1))
    except Exception:  # pragma: no cover
        pass
    return -1


def report() -> str:
    """自检字符串：当前 BLAS 线程数。"""
    return f"[threads] BLAS threads = {blas_threads()}"


if __name__ == "__main__":
    print(report())
