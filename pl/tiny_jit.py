from __future__ import annotations
from dataclasses import dataclass
from time import perf_counter
from typing import Callable, Mapping


@dataclass(frozen=True)
class Const:
    value: int


@dataclass(frozen=True)
class Var:
    name: str


@dataclass(frozen=True)
class Add:
    left: Expr
    right: Expr


@dataclass(frozen=True)
class Mul:
    left: Expr
    right: Expr


Expr = Const | Var | Add | Mul


def interpret(expr: Expr, env: Mapping[str, int]) -> int:
    """Original version: walk the expression tree every time."""
    match expr:
        case Const(value):
            return value
        case Var(name):
            return env[name]
        case Add(left, right):
            return interpret(left, env) + interpret(right, env)
        case Mul(left, right):
            return interpret(left, env) * interpret(right, env)

    raise TypeError(f"unknown expression node: {expr!r}")


def _emit_python(expr: Expr, allowed_names: set[str]) -> str:
    """Emit Python source code for the expression."""
    match expr:
        case Const(value):
            return repr(value)
        case Var(name):
            if name not in allowed_names:
                raise NameError(f"{name!r} is not a JIT parameter")
            return name
        case Add(left, right):
            return "(" + _emit_python(left, allowed_names) + " + " + _emit_python(right, allowed_names) + ")"
        case Mul(left, right):
            return "(" + _emit_python(left, allowed_names) + " * " + _emit_python(right, allowed_names) + ")"

    raise TypeError(f"unknown expression node: {expr!r}")


def find_params(expr: Expr) -> set[str]:
    """Return the names of the parameters (variables) in the expression"""
    match expr:
        case Var(name):
            return {name}
        case Add(left, right) | Mul(left, right):
            return find_params(left) | find_params(right)
    return set()


class TinyJIT:
    """JIT version: compile the expression to a Python function on first call."""

    def __init__(self, expr: Expr) -> None:
        self.expr = expr
        self.source = ""
        self._compiled: Callable[..., int] | None = None
        self.params = tuple(sorted(find_params(expr)))  # in order to sort params

    def __call__(self, *args: int) -> int:
        if self._compiled is None:
            self._compiled = self.compile()
        return self._compiled(*args)

    def compile(self) -> Callable[..., int]:
        arguments = ", ".join(self.params)
        body = _emit_python(self.expr, set(self.params))
        self.source = (
            f"def _jit({arguments}):\n"
            f"    return {body}\n"
        )
        namespace = {}
        exec(self.source, namespace)
        return namespace["_jit"]


def build_example_expr() -> Expr:
    x = Var("x")
    return Mul(
        Add(
            Add(
                Mul(x, x),
                Mul(Const(2), x),
            ),
            Const(1)
        ),
        Add(x, Const(3))
    )


def run_original(expr: Expr, n: int) -> int:
    total = 0
    for x in range(n):
        total += interpret(expr, {"x": x})
    return total


def run_jit(jitted: TinyJIT, n: int) -> int:
    total = 0
    for x in range(n):
        total += jitted(x)
    return total


def benchmark(label: str, fn: Callable[[], int]) -> int:
    start = perf_counter()
    result = fn()
    elapsed = perf_counter() - start
    print(f"{label:<9} result={result} elapsed={elapsed:.4f}s")
    return result


def main() -> None:
    expr = build_example_expr()
    jitted = TinyJIT(expr)

    print("same input:")
    print(f"  original interpret(x=5) = {interpret(expr, {'x': 5})}")
    print(f"  jit first call(x=5)    = {jitted(5)}")

    print("\ngenerated Python:")
    print(jitted.source, end="")

    n = 200_000
    print(f"\nbenchmark: n={n:,}")
    original_result = benchmark("original", lambda: run_original(expr, n))
    jit_result = benchmark("jit", lambda: run_jit(jitted, n))

    assert original_result == jit_result


if __name__ == "__main__":
    main()
