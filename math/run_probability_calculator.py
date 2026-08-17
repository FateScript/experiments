#!/usr/bin/env python3
"""计算指定随机结果连续出现的概率。

这是 Greg Egan 的 ComputeRuns.js 的 Python 实现：
https://www.gregegan.net/scripts/ComputeRuns.js

设每次试验有 ``outcomes`` 个等概率结果，其中某一个是我们关注的
“指定结果”。本模块计算在 ``trials`` 次试验中，该结果至少连续出现
``run_length`` 次的概率，以及首次得到这种连续结果所需的平均试验次数。
"""

import argparse
from collections import deque


# 与原网页计算器保持一致。
MAX_RUN_LENGTH = 2_000
MAX_TRIALS = 2_000_000


def run_probability(outcomes: int, trials: int, run_length: int) -> float:
    """返回指定结果至少连续出现 ``run_length`` 次的概率。

    令 ``p(m, n)`` 表示在 ``m`` 次试验中，指定结果至少连续出现
    ``n`` 次的概率。把原文对序列数量 ``A(m, n)`` 的递推式除以
    ``outcomes ** m``，可得：

    ``p(m,n) = p(m-1,n) + (d-1)/d**(n+1) * (1-p(m-n-1,n))``

    每一步只依赖 ``p(m-1,n)`` 和 ``p(m-n-1,n)``，所以只需保存
    最近 ``n+1`` 个概率，而不必保存全部历史结果。
    """
    assert outcomes >= 2, "outcomes 必须至少为 2"
    assert trials >= 1, "trials 必须至少为 1"
    assert run_length >= 1, "run_length 必须至少为 1"
    assert trials <= MAX_TRIALS, f"trials 不能超过 {MAX_TRIALS:,}"
    assert run_length <= MAX_RUN_LENGTH, (
        f"run_length 不能超过 {MAX_RUN_LENGTH:,}"
    )

    if run_length > trials:
        return 0.0

    # 基础情形：p(n, n) = 1 / d**n。
    probability = outcomes ** (-run_length)
    if run_length == trials:
        return probability

    factor = (outcomes - 1) * outcomes ** (-(run_length + 1))

    # 初始内容依次对应 p(0,n), ..., p(n-1,n), p(n,n)。
    history: deque[float] = deque(
        [0.0] * run_length + [probability],
        maxlen=run_length + 1,
    )

    for _m in range(run_length + 1, trials + 1):
        probability = history[-1] + factor * (1.0 - history[0])
        history.append(probability)

    # 浮点舍入在极端输入下可能产生极微小的越界值。
    return min(1.0, max(0.0, probability))


def expected_trials(outcomes: int, run_length: int) -> int:
    """返回首次得到指定长度连续结果所需的平均试验次数。

    原文推导出的公式为：

    ``E(d,n) = d + d**2 + ... + d**n``
             ``= d * (d**n - 1) / (d - 1)``

    结果必为整数；Python 的任意精度整数可以在这里避免 JavaScript
    浮点数溢出或丢失整数精度。
    """
    assert outcomes >= 2, "outcomes 必须至少为 2"
    assert run_length >= 1, "run_length 必须至少为 1"
    assert run_length <= MAX_RUN_LENGTH, (
        f"run_length 不能超过 {MAX_RUN_LENGTH:,}"
    )
    return outcomes * (outcomes**run_length - 1) // (outcomes - 1)


def main() -> None:
    parser = argparse.ArgumentParser(
        description="计算指定随机结果连续出现的概率和平均等待次数。"
    )
    parser.add_argument("outcomes", type=int, help="每次试验的等概率结果数 d")
    parser.add_argument("trials", type=int, help="试验次数 M")
    parser.add_argument("run_length", type=int, help="连续长度 N")
    args = parser.parse_args()

    probability = run_probability(args.outcomes, args.trials, args.run_length)
    average = expected_trials(args.outcomes, args.run_length)

    print(
        f"在 {args.trials:,} 次试验中，指定结果至少连续出现 "
        f"{args.run_length:,} 次的概率：{probability:.12%}"
    )
    print(f"首次得到这种连续结果所需的平均试验次数：{average:,}")


if __name__ == "__main__":
    main()
