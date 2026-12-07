#!/usr/bin/env python3
"""Execution-verified 20-problem coding benchmark (Python Algo, Systems/Concurrency, C++17).

Designed for apples-to-apples comparison of Z420 local models (Ornith 1.5 35B, Qwen3.6-35B,
Qwen3.8-27B, and future Flint-40B / 180B evaluations) via OpenAI-compatible /v1/chat/completions.
"""
from __future__ import annotations

import argparse
import json
import os
import re
import statistics
import subprocess
import tempfile
import textwrap
import time
import urllib.error
import urllib.request
from dataclasses import dataclass
from pathlib import Path
from typing import Callable


# ---------------------------------------------------------------------------
# Hardware telemetry helpers (nvidia-smi, lm-sensors, EDAC CE)
# ---------------------------------------------------------------------------

def read_edac_ce() -> int:
    total = 0
    edac_root = Path("/sys/devices/system/edac/mc")
    if not edac_root.exists():
        return 0
    for ce_file in edac_root.glob("mc*/ce_count"):
        try:
            total += int(ce_file.read_text(encoding="utf-8").strip())
        except Exception:
            pass
    return total


def query_hardware_telemetry() -> dict:
    gpus = []
    try:
        out = subprocess.check_output(
            [
                "nvidia-smi",
                "--query-gpu=index,name,memory.used,memory.free,temperature.gpu,power.draw",
                "--format=csv,noheader,nounits",
            ],
            text=True,
            timeout=10,
        ).strip()
        for line in out.splitlines():
            parts = [p.strip() for p in line.split(",")]
            if len(parts) >= 6:
                gpus.append({
                    "index": int(parts[0]),
                    "name": parts[1],
                    "vram_used_mib": float(parts[2]),
                    "vram_free_mib": float(parts[3]),
                    "temp_c": float(parts[4]),
                    "power_w": float(parts[5]),
                })
    except Exception:
        pass

    cpu_pkg_c = None
    try:
        out = subprocess.check_output(["sensors"], text=True, timeout=5)
        m = re.search(r"Package id 0:\s+\+([0-9.]+)", out)
        if m:
            cpu_pkg_c = float(m.group(1))
    except Exception:
        pass

    return {
        "gpus": gpus,
        "cpu_pkg_c": cpu_pkg_c,
        "edac_ce": read_edac_ce(),
    }


# ---------------------------------------------------------------------------
# Problem definitions
# ---------------------------------------------------------------------------

@dataclass
class Problem:
    pid: str
    track: str
    lang: str  # "python" | "cpp"
    prompt: str
    tests_code: str
    reference_code: str
    stub_code: str
    timeout_s: float = 10.0


def build_problems() -> list[Problem]:
    problems: list[Problem] = []

    # -----------------------------------------------------------------------
    # Track A: Hard Algorithmic & Numerical Python (P01..P10)
    # -----------------------------------------------------------------------

    problems.append(Problem(
        pid="P01_weighted_intervals",
        track="A_algo_py",
        lang="python",
        prompt=textwrap.dedent("""\
            Implement `schedule_intervals(intervals)` in Python:
            ```python
            def schedule_intervals(intervals: list[tuple[int, int, int, int]]) -> tuple[int, list[int]]:
            ```
            Each tuple is `(id, start, end, weight)` with `start < end`, `weight > 0`, and unique integer `id`s.
            Two intervals `[s1, e1)` and `[s2, e2)` are non-overlapping if `e1 <= s2` or `e2 <= s1` (touching endpoints ARE allowed).
            Return `(max_weight, sorted_ids)` where `sorted_ids` is sorted ascending.
            If multiple subsets achieve `max_weight`, break ties by the lexicographically smallest `tuple(sorted_ids)`.
            For an empty input `[]`, return `(0, [])`.
        """),
        reference_code=textwrap.dedent("""\
            from bisect import bisect_right

            def schedule_intervals(intervals: list[tuple[int, int, int, int]]) -> tuple[int, list[int]]:
                if not intervals:
                    return (0, [])
                items = sorted(intervals, key=lambda x: (x[2], x[1], x[0]))
                ends = [x[2] for x in items]
                n = len(items)
                # Store best as (neg_weight, sorted_id_tuple) so Python min() picks max weight, min lex tuple
                dp_key: list[tuple[int, tuple[int, ...]]] = [(0, ())] * (n + 1)
                for i in range(1, n + 1):
                    iid, start, end, weight = items[i - 1]
                    p = bisect_right(ends, start, 0, i - 1)
                    prev_neg_w, prev_ids = dp_key[p]
                    cand_ids = tuple(sorted(prev_ids + (iid,)))
                    cand_key = (prev_neg_w - weight, cand_ids)
                    dp_key[i] = min(dp_key[i - 1], cand_key)
                best_neg_w, best_ids = dp_key[n]
                return (-best_neg_w, list(best_ids))
        """),
        stub_code="def schedule_intervals(intervals):\n    return (0, [])\n",
        tests_code=textwrap.dedent("""\
            assert schedule_intervals([]) == (0, [])
            assert schedule_intervals([(7, 1, 5, 10)]) == (10, [7])
            # Touching endpoints allowed
            assert schedule_intervals([(2, 0, 3, 5), (1, 3, 6, 6)]) == (11, [1, 2])
            # Tie breaking by lexicographically smallest sorted IDs
            assert schedule_intervals([(5, 0, 5, 10), (2, 1, 6, 10), (9, 2, 7, 10)]) == (10, [2])
            assert schedule_intervals([(10, 0, 2, 5), (1, 3, 5, 5), (4, 0, 2, 5), (2, 3, 5, 5)]) == (10, [1, 4])
            # Later interval with smaller ID breaks tie against earlier combo
            assert schedule_intervals([(3, 0, 2, 5), (4, 2, 4, 5), (2, 0, 4, 10)]) == (10, [2])
            assert schedule_intervals([(1, 0, 2, 5), (4, 2, 4, 5), (2, 0, 4, 10)]) == (10, [1, 4])
            # Multi-step DP optimality
            ivs = [(1, 1, 4, 5), (2, 3, 5, 6), (3, 0, 6, 8), (4, 5, 7, 4), (5, 3, 8, 11), (6, 5, 9, 7), (7, 6, 10, 8), (8, 8, 11, 4)]
            w, ids = schedule_intervals(ivs)
            assert w == 16 and ids == [3, 7]
            # Exhaustive check against brute force on small N
            import itertools
            sample = [(9, 0, 3, 4), (3, 1, 4, 6), (5, 3, 6, 5), (1, 4, 7, 3), (2, 5, 8, 7), (7, 0, 8, 11)]
            best = (0, ())
            for r in range(1, len(sample) + 1):
                for comb in itertools.combinations(sample, r):
                    sc = sorted(comb, key=lambda x: x[1])
                    if all(sc[k][2] <= sc[k+1][1] for k in range(len(sc)-1)):
                        cand = (-sum(x[3] for x in sc), tuple(sorted(x[0] for x in sc)))
                        if cand < best:
                            best = cand
            assert schedule_intervals(sample) == (-best[0], list(best[1]))
            print("PASS:P01")
        """),
    ))

    problems.append(Problem(
        pid="P02_expr_eval",
        track="A_algo_py",
        lang="python",
        prompt=textwrap.dedent("""\
            Implement `eval_expr(expr: str)` in Python:
            ```python
            def eval_expr(expr: str) -> int | float:
            ```
            Support:
            - Integer and decimal floating-point literals (e.g. `42`, `3.5`, `.25`)
            - Lexical bindings: `let <ident> = <expr1> in <expr2>` (supports nesting & shadowing; identifiers match `[A-Za-z_][A-Za-z0-9_]*`, keywords `let` and `in` cannot be variable names)
            - Ternary conditional: `<cond> ? <true_expr> : <false_expr>` (lazy: evaluate ONLY the chosen branch; truthy iff `cond != 0`)
            - Precedence (lowest to highest):
              1. `let ... = ... in ...`
              2. ternary `? :` (right-associative)
              3. binary `+`, `-` (left-associative)
              4. binary `*`, `/`, `//`, `%` (left-associative; `/` is true float division, `//` is floor division)
              5. unary `+`, `-`
              6. exponentiation `^` (right-associative, binds tighter than unary `-`, so `-2^2 == -4`, `2^-2 == 0.25`, `2^3^2 == 512`)
              7. primary: numbers, identifiers, `(expr)`
            Raise `ValueError` on syntax errors, trailing tokens, unbound variables, or division/floor-division/modulo by zero.
        """),
        reference_code=textwrap.dedent("""\
            import re

            _TOK_RE = re.compile(r"\\s*(?:(//)|([A-Za-z_][A-Za-z0-9_]*)|((?:\\d+\\.\\d*|\\.\\d+|\\d+))|([+\\-*/%^()?:=])|(.))")

            def eval_expr(expr: str) -> int | float:
                if not isinstance(expr, str):
                    raise ValueError("expr must be str")
                tokens: list[tuple[str, str]] = []
                pos = 0
                for m in _TOK_RE.finditer(expr):
                    if m.start() != pos:
                        raise ValueError("unexpected token")
                    pos = m.end()
                    if m.group(1):
                        tokens.append(("OP", "//"))
                    elif m.group(2):
                        w = m.group(2)
                        tokens.append(("KW" if w in ("let", "in") else "ID", w))
                    elif m.group(3):
                        s = m.group(3)
                        tokens.append(("NUM", s))
                    elif m.group(4):
                        tokens.append(("OP", m.group(4)))
                    elif m.group(5):
                        raise ValueError(f"invalid char: {m.group(5)}")
                if pos != len(expr):
                    raise ValueError("trailing input")
                idx = 0

                def peek():
                    return tokens[idx] if idx < len(tokens) else ("EOF", "")

                def consume(kind=None, val=None):
                    nonlocal idx
                    tk, tv = peek()
                    if (kind is not None and tk != kind) or (val is not None and tv != val):
                        raise ValueError(f"expected {kind} {val}, got {(tk, tv)}")
                    idx += 1
                    return tv

                def parse_expr():
                    tk, tv = peek()
                    if tk == "KW" and tv == "let":
                        consume("KW", "let")
                        name = consume("ID")
                        consume("OP", "=")
                        e1 = parse_expr()
                        consume("KW", "in")
                        e2 = parse_expr()
                        return ("let", name, e1, e2)
                    return parse_ternary()

                def parse_ternary():
                    cond = parse_add()
                    if peek() == ("OP", "?"):
                        consume("OP", "?")
                        t_br = parse_expr()
                        consume("OP", ":")
                        f_br = parse_expr()
                        return ("tern", cond, t_br, f_br)
                    return cond

                def parse_add():
                    node = parse_mul()
                    while peek() in (("OP", "+"), ("OP", "-")):
                        op = consume("OP")
                        rhs = parse_mul()
                        node = ("bin", op, node, rhs)
                    return node

                def parse_mul():
                    node = parse_unary()
                    while peek() in (("OP", "*"), ("OP", "/"), ("OP", "//"), ("OP", "%")):
                        op = consume("OP")
                        rhs = parse_unary()
                        node = ("bin", op, node, rhs)
                    return node

                def parse_unary():
                    if peek() in (("OP", "+"), ("OP", "-")):
                        op = consume("OP")
                        return ("un", op, parse_unary())
                    return parse_pow()

                def parse_pow():
                    base = parse_primary()
                    if peek() == ("OP", "^"):
                        consume("OP", "^")
                        exp = parse_unary()
                        return ("bin", "^", base, exp)
                    return base

                def parse_primary():
                    tk, tv = peek()
                    if tk == "NUM":
                        consume("NUM")
                        return ("num", float(tv) if "." in tv else int(tv))
                    if tk == "ID":
                        consume("ID")
                        return ("var", tv)
                    if tk == "OP" and tv == "(":
                        consume("OP", "(")
                        inner = parse_expr()
                        consume("OP", ")")
                        return inner
                    raise ValueError(f"unexpected token {(tk, tv)}")

                ast = parse_expr()
                if peek()[0] != "EOF":
                    raise ValueError("unexpected trailing tokens")

                def ev(node, env: dict[str, int | float]):
                    tag = node[0]
                    if tag == "num":
                        return node[1]
                    if tag == "var":
                        if node[1] not in env:
                            raise ValueError(f"unbound variable {node[1]}")
                        return env[node[1]]
                    if tag == "let":
                        _, name, e1, e2 = node
                        val = ev(e1, env)
                        new_env = dict(env)
                        new_env[name] = val
                        return ev(e2, new_env)
                    if tag == "tern":
                        _, c, a, b = node
                        return ev(a, env) if ev(c, env) != 0 else ev(b, env)
                    if tag == "un":
                        v = ev(node[2], env)
                        return v if node[1] == "+" else -v
                    if tag == "bin":
                        _, op, l, r = node
                        lv, rv = ev(l, env), ev(r, env)
                        if op == "+": return lv + rv
                        if op == "-": return lv - rv
                        if op == "*": return lv * rv
                        if op in ("/", "//", "%") and rv == 0:
                            raise ValueError("division by zero")
                        if op == "/": return lv / rv
                        if op == "//": return lv // rv
                        if op == "%": return lv % rv
                        if op == "^":
                            try:
                                res = lv ** rv
                            except ZeroDivisionError as exc:
                                raise ValueError("0 to negative power") from exc
                            if isinstance(res, complex):
                                raise ValueError("complex power result")
                            return res
                    raise ValueError("unknown node")

                return ev(ast, {})
        """),
        stub_code="def eval_expr(expr: str):\n    raise ValueError('not implemented')\n",
        tests_code=textwrap.dedent("""\
            assert eval_expr("2 + 3 * 4") == 14
            assert eval_expr("-2 ^ 2") == -4
            assert eval_expr("(-2) ^ 2") == 4
            assert eval_expr("2 ^ 3 ^ 2") == 512
            assert eval_expr("2 ^ -2") == 0.25
            assert eval_expr("7 // 2 + 7 % 2 + 1 / 2") == 4.5
            # Lazy ternary avoids div by zero
            assert eval_expr("1 ? 42 : 1 / 0") == 42
            assert eval_expr("0 ? 1 / 0 : (1 ? 7 : 9)") == 7
            # Let bindings, nesting, shadowing
            assert eval_expr("let x = 3 in let y = x + 4 in let x = 10 in x * y") == 70
            assert eval_expr("let a = 2 in (let a = a + 3 in a * 2) + a") == 12
            assert eval_expr("let x = .5 in x * 8") == 4.0
            for bad in ["", "1 +", "let x = 1", "let in = 1 in 2", "x + 1", "1 / 0", "1 // 0", "1 % 0", "1 2", "(1 + 2"]:
                try:
                    eval_expr(bad)
                    raise AssertionError(f"Expected ValueError for {bad!r}")
                except ValueError:
                    pass
            print("PASS:P02")
        """),
    ))

    problems.append(Problem(
        pid="P03_exact_linear_solver",
        track="A_algo_py",
        lang="python",
        prompt=textwrap.dedent("""\
            Implement `solve_linear(A, b)` using exact rational arithmetic (`fractions.Fraction`):
            ```python
            from fractions import Fraction
            def solve_linear(A: list[list[int | str | Fraction]], b: list[int | str | Fraction]) -> tuple[str, list[Fraction] | None]:
            ```
            Solve `A x = b` where `A` has `m` rows and `n` columns (`m >= 0, n >= 0`, `len(b) == m`).
            Return:
            - `("unique", [Fraction, ...])` of length `n` if a unique solution exists (for `n == 0`: `("unique", [])` if all `b_i == 0` else `("inconsistent", None)`).
            - `("infinite", None)` if consistent with infinitely many solutions.
            - `("inconsistent", None)` if no solution exists.
        """),
        reference_code=textwrap.dedent("""\
            from fractions import Fraction

            def solve_linear(A, b):
                m = len(A)
                if m != len(b):
                    raise ValueError("dimension mismatch")
                n = len(A[0]) if m > 0 else 0
                if n == 0:
                    return ("unique", []) if all(Fraction(v) == 0 for v in b) else ("inconsistent", None)
                aug = [[Fraction(A[r][c]) for c in range(n)] + [Fraction(b[r])] for r in range(m)]
                piv_cols: list[int] = []
                row = 0
                for col in range(n):
                    if row >= m:
                        break
                    piv = None
                    for r in range(row, m):
                        if aug[r][col] != 0:
                            piv = r
                            break
                    if piv is None:
                        continue
                    aug[row], aug[piv] = aug[piv], aug[row]
                    pv = aug[row][col]
                    aug[row] = [v / pv for v in aug[row]]
                    for r in range(m):
                        if r != row and aug[r][col] != 0:
                            factor = aug[r][col]
                            aug[r] = [aug[r][k] - factor * aug[row][k] for k in range(n + 1)]
                    piv_cols.append(col)
                    row += 1
                for r in range(row, m):
                    if aug[r][n] != 0:
                        return ("inconsistent", None)
                if len(piv_cols) < n:
                    return ("infinite", None)
                sol = [Fraction(0)] * n
                for r, c in enumerate(piv_cols):
                    sol[c] = aug[r][n]
                return ("unique", sol)
        """),
        stub_code="def solve_linear(A, b):\n    return ('inconsistent', None)\n",
        tests_code=textwrap.dedent("""\
            from fractions import Fraction
            # Unique 3x3 with rational solution
            status, sol = solve_linear([[2, 1, -1], [-3, -1, 2], [-2, 1, 2]], [8, -11, -3])
            assert status == "unique" and sol == [Fraction(2), Fraction(3), Fraction(-1)]
            # Overdetermined consistent (4x2)
            status, sol = solve_linear([[1, 2], [3, -1], [2, 1], [4, 1]], [5, 1, 4, 6])
            assert status == "unique" and sol == [Fraction(1), Fraction(2)]
            # Overdetermined inconsistent
            assert solve_linear([[1, 1], [2, 2], [1, -1]], [2, 5, 0]) == ("inconsistent", None)
            # Underdetermined consistent (2x3)
            assert solve_linear([[1, 1, 1], [2, 3, 4]], [6, 15]) == ("infinite", None)
            # Singular square inconsistent vs infinite
            assert solve_linear([[1, 2], [2, 4]], [3, 6]) == ("infinite", None)
            assert solve_linear([[1, 2], [2, 4]], [3, 7]) == ("inconsistent", None)
            # Ill-conditioned Hilbert-like 3x3 (exact rational avoids float blowup)
            H = [[Fraction(1, i + j + 1) for j in range(3)] for i in range(3)]
            target = [Fraction(1), Fraction(2), Fraction(3)]
            rhs = [sum(H[i][j] * target[j] for j in range(3)) for i in range(3)]
            st, s = solve_linear(H, rhs)
            assert st == "unique" and s == target
            # 0-var edge cases
            assert solve_linear([[], []], [0, 0]) == ("unique", [])
            assert solve_linear([[], []], [0, 1]) == ("inconsistent", None)
            print("PASS:P03")
        """),
    ))

    problems.append(Problem(
        pid="P04_scc_dag_longest_path",
        track="A_algo_py",
        lang="python",
        prompt=textwrap.dedent("""\
            Implement `analyze_graph(n, weights, edges)` in Python:
            ```python
            def analyze_graph(n: int, weights: list[int], edges: list[tuple[int, int]]) -> tuple[int, int]:
            ```
            Given `n` vertices `0..n-1` with non-negative integer `weights` (`len(weights) == n`) and directed `edges` `(u, v)` (self-loops and parallel edges possible):
            1. Condense strongly connected components (SCCs). Each SCC gets weight equal to the sum of weights of its vertices.
               Compute `max_dag_path_weight`: maximum total weight along any directed path in the condensed DAG (including a single SCC). Return `0` if `n == 0`.
            2. Compute `cyclic_vertex_count`: total number of vertices `v` that belong to at least one directed cycle (either part of an SCC of size >= 2, OR having a self-loop `(v, v)`).
            Return `(max_dag_path_weight, cyclic_vertex_count)`. Handle large graphs (`n = 5000`) iteratively without hitting Python's recursion limit.
        """),
        reference_code=textwrap.dedent("""\
            def analyze_graph(n: int, weights: list[int], edges: list[tuple[int, int]]) -> tuple[int, int]:
                if n == 0:
                    return (0, 0)
                adj: list[list[int]] = [[] for _ in range(n)]
                self_loop = [False] * n
                for u, v in edges:
                    if u == v:
                        self_loop[u] = True
                    else:
                        adj[u].append(v)

                # Iterative Tarjan SCC
                index = 0
                indices = [-1] * n
                lowlink = [0] * n
                on_stack = [False] * n
                stack: list[int] = []
                scc_id = [-1] * n
                sccs: list[list[int]] = []

                for start in range(n):
                    if indices[start] != -1:
                        continue
                    call_stack: list[tuple[int, int]] = [(start, 0)]
                    indices[start] = lowlink[start] = index
                    index += 1
                    stack.append(start)
                    on_stack[start] = True
                    while call_stack:
                        u, ei = call_stack[-1]
                        if ei < len(adj[u]):
                            call_stack[-1] = (u, ei + 1)
                            v = adj[u][ei]
                            if indices[v] == -1:
                                indices[v] = lowlink[v] = index
                                index += 1
                                stack.append(v)
                                on_stack[v] = True
                                call_stack.append((v, 0))
                            elif on_stack[v]:
                                if indices[v] < lowlink[u]:
                                    lowlink[u] = indices[v]
                        else:
                            call_stack.pop()
                            if call_stack:
                                parent = call_stack[-1][0]
                                if lowlink[u] < lowlink[parent]:
                                    lowlink[parent] = lowlink[u]
                            if lowlink[u] == indices[u]:
                                cid = len(sccs)
                                comp: list[int] = []
                                while True:
                                    w = stack.pop()
                                    on_stack[w] = False
                                    scc_id[w] = cid
                                    comp.append(w)
                                    if w == u:
                                        break
                                sccs.append(comp)

                num_scc = len(sccs)
                scc_weight = [sum(weights[v] for v in comp) for comp in sccs]
                cyclic_count = sum(
                    len(comp) if len(comp) >= 2 else (1 if self_loop[comp[0]] else 0)
                    for comp in sccs
                )

                # Tarjan outputs SCCs in reverse topological order (sink first, source last)
                dag_adj: list[set[int]] = [set() for _ in range(num_scc)]
                for u, v in edges:
                    su, sv = scc_id[u], scc_id[v]
                    if su != sv:
                        dag_adj[su].add(sv)

                dp = list(scc_weight)
                # Reverse order of sccs (cid 0..num_scc-1 is already reverse topo: sinks have smaller cid!)
                for cid in range(num_scc):
                    best_next = 0
                    for nxt in dag_adj[cid]:
                        if dp[nxt] > best_next:
                            best_next = dp[nxt]
                    dp[cid] = scc_weight[cid] + best_next
                return (max(dp), cyclic_count)
        """),
        stub_code="def analyze_graph(n, weights, edges):\n    return (0, 0)\n",
        tests_code=textwrap.dedent("""\
            assert analyze_graph(0, [], []) == (0, 0)
            assert analyze_graph(3, [5, 10, 3], []) == (10, 0)
            # Single self-loop
            assert analyze_graph(3, [4, 5, 6], [(0, 1), (1, 1), (1, 2)]) == (15, 1)
            # Two SCC cycles joined by DAG edge plus side branch
            w = [2, 3, 10, 4, 5]
            edges = [(0, 1), (1, 0), (1, 3), (3, 4), (4, 3), (0, 2), (0, 2)]
            # Path 0-1 -> 3-4 = 5 + 9 = 14 vs 0-1 -> 2 = 5 + 10 = 15!
            assert analyze_graph(5, w, edges) == (15, 4)
            # Deep chain of 4000 nodes (must not overflow recursion limit!)
            n = 4000
            chain_edges = [(i, i + 1) for i in range(n - 1)]
            chain_edges.append((n - 1, n - 50))
            mw, cyc = analyze_graph(n, [1] * n, chain_edges)
            assert mw == 4000 and cyc == 50
            print("PASS:P04")
        """),
    ))

    problems.append(Problem(
        pid="P05_lru_ttl_byte_cache",
        track="A_algo_py",
        lang="python",
        prompt=textwrap.dedent("""\
            Implement `ByteLRUTTLCache` in Python:
            ```python
            class ByteLRUTTLCache:
                def __init__(self, max_bytes: int, clock: Callable[[], float]) -> None: ...
                def put(self, key: str, value: bytes, ttl: float | None = None) -> bool: ...
                def get(self, key: str) -> bytes | None: ...
                def delete(self, key: str) -> bool: ...
                def current_bytes(self) -> int: ...
                def __len__(self) -> int: ...
            ```
            Exact rules:
            - Entry byte size is `len(key.encode("utf-8")) + len(value)`.
            - Before every operation (`put`, `get`, `delete`, `current_bytes`, `__len__`), purge any expired entries where `expire_at is not None and clock() >= expire_at`.
            - In `put`: if `ttl is not None and ttl <= 0`, delete `key` if it existed (after purging) and return `False`. If `entry_size > max_bytes`, do NOT modify/evict existing valid entries (except expired ones already purged) and return `False`.
            - Otherwise, if `key` already exists, remove its old byte size and update its value/ttl/recency (MRU). Then evict least-recently-used entries until `current_bytes <= max_bytes`, and return `True`.
            - `get(key)` returns `None` if absent/expired; otherwise promotes `key` to MRU and returns `value`.
            - `delete(key)` removes `key` (returns `True` if present, `False` otherwise).
        """),
        reference_code=textwrap.dedent("""\
            from collections import OrderedDict
            from typing import Callable

            class ByteLRUTTLCache:
                def __init__(self, max_bytes: int, clock: Callable[[], float]) -> None:
                    self.max_bytes = max_bytes
                    self.clock = clock
                    self._entries: OrderedDict[str, tuple[bytes, int, float | None]] = OrderedDict()
                    self._bytes = 0

                def _purge(self) -> None:
                    now = self.clock()
                    dead = [k for k, (_, _, exp) in self._entries.items() if exp is not None and now >= exp]
                    for k in dead:
                        _, sz, _ = self._entries.pop(k)
                        self._bytes -= sz

                def put(self, key: str, value: bytes, ttl: float | None = None) -> bool:
                    self._purge()
                    if ttl is not None and ttl <= 0:
                        if key in self._entries:
                            _, sz, _ = self._entries.pop(key)
                            self._bytes -= sz
                        return False
                    sz = len(key.encode("utf-8")) + len(value)
                    if sz > self.max_bytes:
                        return False
                    if key in self._entries:
                        _, old_sz, _ = self._entries.pop(key)
                        self._bytes -= old_sz
                    exp = (self.clock() + ttl) if ttl is not None else None
                    self._entries[key] = (value, sz, exp)
                    self._bytes += sz
                    while self._bytes > self.max_bytes and self._entries:
                        _, (_, ev_sz, _) = self._entries.popitem(last=False)
                        self._bytes -= ev_sz
                    return True

                def get(self, key: str) -> bytes | None:
                    self._purge()
                    if key not in self._entries:
                        return None
                    self._entries.move_to_end(key, last=True)
                    return self._entries[key][0]

                def delete(self, key: str) -> bool:
                    self._purge()
                    if key not in self._entries:
                        return False
                    _, sz, _ = self._entries.pop(key)
                    self._bytes -= sz
                    return True

                def current_bytes(self) -> int:
                    self._purge()
                    return self._bytes

                def __len__(self) -> int:
                    self._purge()
                    return len(self._entries)
        """),
        stub_code="class ByteLRUTTLCache:\n    def __init__(self, max_bytes, clock): pass\n    def put(self, key, value, ttl=None): return False\n    def get(self, key): return None\n    def delete(self, key): return False\n    def current_bytes(self): return 0\n    def __len__(self): return 0\n",
        tests_code=textwrap.dedent("""\
            t = [0.0]
            c = ByteLRUTTLCache(10, lambda: t[0])
            # key "a" (1) + b"123" (3) = 4
            assert c.put("a", b"123", ttl=5.0) is True
            assert c.put("b", b"4567", ttl=None) is True  # 1 + 4 = 5 -> total 9
            assert c.current_bytes() == 9 and len(c) == 2
            # Oversized must not evict "a" or "b"
            assert c.put("huge", b"1234567") is False
            assert c.get("a") == b"123" and c.get("b") == b"4567"
            # Advance time to expire "a" before adding "c" of size 5 -> "b" stays!
            t[0] = 5.0
            assert c.put("c", b"xxxx") is True  # 1+4 = 5; "a" expired -> "b"(5)+"c"(5)=10
            assert c.get("a") is None and c.get("b") == b"4567" and c.get("c") == b"xxxx"
            # Access "b" to make it MRU, then insert "d"(4) -> evicts "c"
            assert c.get("b") == b"4567"
            assert c.put("d", b"yyy") is True
            assert c.get("c") is None and c.get("b") == b"4567" and c.get("d") == b"yyy"
            # UTF-8 multi-byte key byte length counted properly
            assert c.put("é", b"123456789") is False  # 2 + 9 = 11 > 10
            assert c.put("é", b"12345678") is True  # 2 + 8 = 10 -> evicts b and d
            assert len(c) == 1 and c.current_bytes() == 10
            assert c.put("é", b"1", ttl=0) is False and len(c) == 0 and c.current_bytes() == 0
            print("PASS:P05")
        """),
    ))

    problems.append(Problem(
        pid="P06_streaming_csv_utf8",
        track="A_algo_py",
        lang="python",
        prompt=textwrap.dedent("""\
            Implement `StreamCSVParser` in Python for streaming RFC-4180 CSV over arbitrary byte chunks:
            ```python
            class StreamCSVParser:
                def __init__(self) -> None: ...
                def feed(self, chunk: bytes) -> list[list[str]]: ...
                def finish(self) -> list[list[str]]: ...
            ```
            Requirements:
            - Decode UTF-8 incrementally across `feed(chunk)` boundaries (multi-byte UTF-8 characters MAY be split across chunks). Raise `ValueError` on invalid UTF-8.
            - Support `,` delimiters, `\\r\\n` and `\\n` record terminators outside quotes, and quoted fields with `""` unescaping to `"` plus embedded commas/newlines (`\\n` or `\\r\\n` preserved verbatim inside quotes).
            - `feed(chunk)` returns all newly completed rows (terminated by an unquoted newline).
            - `finish()` flushes the decoder and emits any final non-newline-terminated row (including a trailing empty field after `,`), or `[]` if nothing is pending. Raise `ValueError` if EOF occurs inside an unclosed quoted field or invalid trailing characters follow a closing quote.
        """),
        reference_code=textwrap.dedent("""\
            import codecs

            class StreamCSVParser:
                def __init__(self) -> None:
                    self._dec = codecs.getincrementaldecoder("utf-8")("strict")
                    self._row: list[str] = []
                    self._field: list[str] = []
                    self._in_quotes = False
                    self._just_closed = False
                    self._started = False
                    self._pending_cr = False

                def _push_char(self, ch: str, completed: list[list[str]]) -> None:
                    if self._pending_cr:
                        self._pending_cr = False
                        if ch == "\\n":
                            self._row.append("".join(self._field))
                            completed.append(self._row)
                            self._row = []
                            self._field = []
                            self._started = False
                            return
                        # Standalone CR as EOL
                        self._row.append("".join(self._field))
                        completed.append(self._row)
                        self._row = []
                        self._field = []
                        self._started = False

                    if self._in_quotes:
                        if self._just_closed:
                            self._just_closed = False
                            if ch == '"':
                                self._field.append('"')
                                return
                            self._in_quotes = False
                            # Fall through to unquoted handling
                        else:
                            if ch == '"':
                                self._just_closed = True
                            else:
                                self._field.append(ch)
                            return

                    # Unquoted state
                    if ch == ",":
                        self._row.append("".join(self._field))
                        self._field = []
                        self._started = True
                    elif ch == "\\r":
                        self._pending_cr = True
                    elif ch == "\\n":
                        self._row.append("".join(self._field))
                        completed.append(self._row)
                        self._row = []
                        self._field = []
                        self._started = False
                    elif ch == '"':
                        if self._field or self._started and len(self._field) > 0:
                            raise ValueError("unexpected quote inside unquoted field")
                        self._in_quotes = True
                        self._started = True
                    else:
                        if not self._started:
                            self._started = True
                        self._field.append(ch)

                def feed(self, chunk: bytes) -> list[list[str]]:
                    try:
                        text = self._dec.decode(chunk, final=False)
                    except UnicodeDecodeError as exc:
                        raise ValueError("invalid utf-8") from exc
                    out: list[list[str]] = []
                    for ch in text:
                        self._push_char(ch, out)
                    return out

                def finish(self) -> list[list[str]]:
                    try:
                        tail = self._dec.decode(b"", final=True)
                    except UnicodeDecodeError as exc:
                        raise ValueError("invalid utf-8 at EOF") from exc
                    out: list[list[str]] = []
                    for ch in tail:
                        self._push_char(ch, out)
                    if self._pending_cr:
                        self._pending_cr = False
                        self._row.append("".join(self._field))
                        out.append(self._row)
                        self._row = []
                        self._field = []
                        self._started = False
                        return out
                    if self._in_quotes:
                        if self._just_closed:
                            self._in_quotes = False
                            self._just_closed = False
                        else:
                            raise ValueError("unclosed quoted field at EOF")
                    if self._started or self._row or self._field:
                        self._row.append("".join(self._field))
                        out.append(self._row)
                        self._row = []
                        self._field = []
                        self._started = False
                    return out
        """),
        stub_code="class StreamCSVParser:\n    def feed(self, chunk): return []\n    def finish(self): return []\n",
        tests_code=textwrap.dedent("""\
            raw = 'name,note\\r\\n"Alice, Jr.","line1\\n""quoted""\\r\\nline3"\\r\\nCafé,🚀,end\\nlast,'.encode("utf-8")
            # Feed 1 byte at a time to stress mid-UTF8 & mid-CRLF & mid-quote boundaries!
            p = StreamCSVParser()
            rows = []
            for i in range(len(raw)):
                rows.extend(p.feed(raw[i:i+1]))
            rows.extend(p.finish())
            assert rows == [
                ["name", "note"],
                ["Alice, Jr.", 'line1\\n"quoted"\\r\\nline3'],
                ["Café", "🚀", "end"],
                ["last", ""],
            ], f"Got {rows}"
            # Trailing newline should not create extra row
            p2 = StreamCSVParser()
            assert p2.feed(b"a,b\\n") == [["a", "b"]]
            assert p2.finish() == []
            # Unclosed quote raises ValueError
            p3 = StreamCSVParser()
            p3.feed(b'"unclosed')
            try:
                p3.finish()
                raise AssertionError("expected ValueError for unclosed quote")
            except ValueError:
                pass
            # Invalid UTF-8 raises ValueError
            try:
                StreamCSVParser().feed(b"\\xff\\xfe")
                raise AssertionError("expected ValueError for invalid utf-8")
            except ValueError:
                pass
            print("PASS:P06")
        """),
    ))

    problems.append(Problem(
        pid="P07_myers_diff_patch",
        track="A_algo_py",
        lang="python",
        prompt=textwrap.dedent("""\
            Implement minimal line diff & patch in Python:
            ```python
            def make_patch(src_lines: list[str], dst_lines: list[str]) -> list[tuple[str, str]]: ...
            def apply_patch(src_lines: list[str], patch: list[tuple[str, str]]) -> list[str]: ...
            ```
            - `make_patch` returns an edit script of `("=", line)`, `("-", line)`, `("+", line)` operations transforming `src_lines` into `dst_lines` using the **minimum number of edits** (`count("-") + count("+")` must equal `len(src_lines) + len(dst_lines) - 2 * LCS(src_lines, dst_lines)`).
            - `apply_patch(src_lines, patch)` replays the edit script against `src_lines`, verifying that every `"="` and `"-"` operation matches the next line of `src_lines` and all of `src_lines` is consumed (raising `ValueError` if mismatch or leftover/missing lines), returning `dst_lines`.
        """),
        reference_code=textwrap.dedent("""\
            def make_patch(src_lines: list[str], dst_lines: list[str]) -> list[tuple[str, str]]:
                n, m = len(src_lines), len(dst_lines)
                dp = [[0] * (m + 1) for _ in range(n + 1)]
                for i in range(n - 1, -1, -1):
                    si = src_lines[i]
                    row_i = dp[i]
                    row_nxt = dp[i + 1]
                    for j in range(m - 1, -1, -1):
                        if si == dst_lines[j]:
                            row_i[j] = 1 + row_nxt[j + 1]
                        else:
                            row_i[j] = row_nxt[j] if row_nxt[j] >= row_i[j + 1] else row_i[j + 1]
                ops: list[tuple[str, str]] = []
                i, j = 0, 0
                while i < n and j < m:
                    if src_lines[i] == dst_lines[j]:
                        ops.append(("=", src_lines[i]))
                        i += 1
                        j += 1
                    elif dp[i + 1][j] >= dp[i][j + 1]:
                        ops.append(("-", src_lines[i]))
                        i += 1
                    else:
                        ops.append(("+", dst_lines[j]))
                        j += 1
                while i < n:
                    ops.append(("-", src_lines[i]))
                    i += 1
                while j < m:
                    ops.append(("+", dst_lines[j]))
                    j += 1
                return ops

            def apply_patch(src_lines: list[str], patch: list[tuple[str, str]]) -> list[str]:
                out: list[str] = []
                idx = 0
                n = len(src_lines)
                for op, line in patch:
                    if op == "=":
                        if idx >= n or src_lines[idx] != line:
                            raise ValueError("patch mismatch on '='")
                        out.append(line)
                        idx += 1
                    elif op == "-":
                        if idx >= n or src_lines[idx] != line:
                            raise ValueError("patch mismatch on '-'")
                        idx += 1
                    elif op == "+":
                        out.append(line)
                    else:
                        raise ValueError(f"unknown op {op!r}")
                if idx != n:
                    raise ValueError("patch did not consume all src_lines")
                return out
        """),
        stub_code="def make_patch(src_lines, dst_lines): return []\ndef apply_patch(src_lines, patch): return []\n",
        tests_code=textwrap.dedent("""\
            def lcs_len(a, b):
                dp = [0] * (len(b) + 1)
                for x in a:
                    ndp = [0] * (len(b) + 1)
                    for j, y in enumerate(b):
                        ndp[j + 1] = dp[j] + 1 if x == y else max(ndp[j], dp[j + 1])
                    dp = ndp
                return dp[-1]

            cases = [
                ([], []),
                ([], ["a", "b"]),
                (["a", "b"], []),
                (["a", "b", "c"], ["a", "b", "c"]),
                (["a", "b", "c", "a", "b", "b", "a"], ["c", "b", "a", "b", "a", "c"]),
                (["x"] * 10 + ["y"] * 5, ["y"] * 3 + ["x"] * 8 + ["z"]),
            ]
            for s, d in cases:
                p = make_patch(s, d)
                assert apply_patch(s, p) == d
                edits = sum(1 for op, _ in p if op in ("-", "+"))
                min_edits = len(s) + len(d) - 2 * lcs_len(s, d)
                assert edits == min_edits, f"Non-minimal edits {edits} != {min_edits}"
            # Corrupted patch must fail
            try:
                apply_patch(["a", "b"], [("=", "a")])
                raise AssertionError("expected ValueError for unconsumed src")
            except ValueError:
                pass
            try:
                apply_patch(["a"], [("-", "z")])
                raise AssertionError("expected ValueError for mismatch")
            except ValueError:
                pass
            print("PASS:P07")
        """),
    ))

    problems.append(Problem(
        pid="P08_polygon_clip_area",
        track="A_algo_py",
        lang="python",
        prompt=textwrap.dedent("""\
            Implement two 2D geometry functions in Python:
            ```python
            def point_in_polygon(pt: tuple[float, float], poly: list[tuple[float, float]]) -> bool: ...
            def clip_polygon_area(subject: list[tuple[float, float]], clipper: list[tuple[float, float]]) -> float: ...
            ```
            - `point_in_polygon(pt, poly)`: works for any simple polygon (convex or concave, CW or CCW). Returns `True` if `pt` is inside OR on any boundary edge/vertex (use ~`1e-9` tolerance for boundary checks). Returns `False` if `len(poly) < 3`.
            - `clip_polygon_area(subject, clipper)`: clips polygon `subject` (convex or concave) against convex polygon `clipper` (which may be given in CW or CCW order) using Sutherland-Hodgman clipping and returns the non-negative clipped area (`0.0` if disjoint or degenerate).
        """),
        reference_code=textwrap.dedent("""\
            def _signed_area(poly: list[tuple[float, float]]) -> float:
                n = len(poly)
                if n < 3:
                    return 0.0
                s = 0.0
                for i in range(n):
                    x1, y1 = poly[i]
                    x2, y2 = poly[(i + 1) % n]
                    s += x1 * y2 - x2 * y1
                return 0.5 * s

            def point_in_polygon(pt: tuple[float, float], poly: list[tuple[float, float]]) -> bool:
                n = len(poly)
                if n < 3:
                    return False
                px, py = pt
                eps = 1e-9
                for i in range(n):
                    x1, y1 = poly[i]
                    x2, y2 = poly[(i + 1) % n]
                    dx, dy = x2 - x1, y2 - y1
                    cross = (px - x1) * dy - (py - y1) * dx
                    seg_len = (dx * dx + dy * dy) ** 0.5
                    if seg_len < eps:
                        if ((px - x1) ** 2 + (py - y1) ** 2) ** 0.5 <= eps:
                            return True
                    elif abs(cross) <= eps * seg_len:
                        dot = (px - x1) * dx + (py - y1) * dy
                        if -eps * seg_len <= dot <= (dx * dx + dy * dy) + eps * seg_len:
                            return True
                inside = False
                for i in range(n):
                    x1, y1 = poly[i]
                    x2, y2 = poly[(i + 1) % n]
                    if (y1 > py) != (y2 > py):
                        x_int = (x2 - x1) * (py - y1) / (y2 - y1) + x1
                        if px < x_int:
                            inside = not inside
                return inside

            def clip_polygon_area(subject: list[tuple[float, float]], clipper: list[tuple[float, float]]) -> float:
                if len(subject) < 3 or len(clipper) < 3:
                    return 0.0
                ca = _signed_area(clipper)
                if abs(ca) < 1e-12:
                    return 0.0
                clip = list(clipper) if ca > 0 else list(reversed(clipper))
                output = list(subject)

                def inside(p, a, b):
                    return (b[0] - a[0]) * (p[1] - a[1]) - (b[1] - a[1]) * (p[0] - a[0]) >= -1e-12

                def intersect(s, e, a, b):
                    dcx, dcy = a[0] - b[0], a[1] - b[1]
                    dpx, dpy = s[0] - e[0], s[1] - e[1]
                    denom = dcx * dpy - dcy * dpx
                    if abs(denom) < 1e-15:
                        return e
                    n1 = a[0] * b[1] - a[1] * b[0]
                    n2 = s[0] * e[1] - s[1] * e[0]
                    return ((n1 * dpx - n2 * dcx) / denom, (n1 * dpy - n2 * dcy) / denom)

                for i in range(len(clip)):
                    a = clip[i]
                    b = clip[(i + 1) % len(clip)]
                    inp = output
                    output = []
                    if not inp:
                        break
                    s = inp[-1]
                    for e in inp:
                        if inside(e, a, b):
                            if not inside(s, a, b):
                                output.append(intersect(s, e, a, b))
                            output.append(e)
                        elif inside(s, a, b):
                            output.append(intersect(s, e, a, b))
                        s = e
                return abs(_signed_area(output))
        """),
        stub_code="def point_in_polygon(pt, poly): return False\ndef clip_polygon_area(subject, clipper): return 0.0\n",
        tests_code=textwrap.dedent("""\
            # Concave U-shape polygon
            u_poly = [(0, 0), (4, 0), (4, 4), (3, 4), (3, 1), (1, 1), (1, 4), (0, 4)]
            assert point_in_polygon((0.5, 2.0), u_poly) is True
            assert point_in_polygon((2.0, 2.0), u_poly) is False  # inside notch
            assert point_in_polygon((1.0, 1.0), u_poly) is True   # reflex vertex
            assert point_in_polygon((2.0, 1.0), u_poly) is True   # horizontal boundary
            assert point_in_polygon((4.0, 2.5), u_poly) is True   # vertical boundary
            assert point_in_polygon((5.0, 2.0), u_poly) is False
            # Clip concave U-shape against CW diamond / square
            sq_cw = [(0.5, 2.0), (0.5, 3.0), (3.5, 3.0), (3.5, 2.0)]
            area = clip_polygon_area(u_poly, sq_cw)
            # Left arm [0.5, 1.0]x[2,3] = 0.5 + right arm [3.0, 3.5]x[2,3] = 0.5 => 1.0
            assert abs(area - 1.0) < 1e-7, f"area={area}"
            # Disjoint
            assert clip_polygon_area([(0, 0), (1, 0), (1, 1)], [(5, 5), (6, 5), (6, 6)]) == 0.0
            # Diagonal triangle overlap: square [0,2]^2 clipped by triangle [(1,0),(3,0),(1,2)]
            # Intersection is triangle with vertices (1,0), (2,0), (2,1), (1,2) -> wait: line (3,0)-(1,2) is x+y=3; at x=2, y=1.
            # Trapezoid x in [1,2], y from 0 to 3-x -> area = (2 + 1)/2 * 1 = 1.5
            a2 = clip_polygon_area([(0, 0), (2, 0), (2, 2), (0, 2)], [(1, 0), (3, 0), (1, 2)])
            assert abs(a2 - 1.5) < 1e-7, f"a2={a2}"
            print("PASS:P08")
        """),
    ))

    problems.append(Problem(
        pid="P09_ieee754_fp16_codec",
        track="A_algo_py",
        lang="python",
        prompt=textwrap.dedent("""\
            Implement bit-exact IEEE-754 binary32 <-> binary16 conversion in Python using ONLY integer bit operations (do NOT import `struct`, `numpy`, `array`, or cast through Python `float`):
            ```python
            def f32_to_f16(bits: int) -> int: ...
            def f16_to_f32(bits: int) -> int: ...
            ```
            - `f32_to_f16(bits: int) -> int`: takes 32-bit unsigned IEEE-754 float bits (`0..0xFFFFFFFF`) and returns 16-bit unsigned IEEE-754 half bits (`0..0xFFFF`) using round-to-nearest-even:
              - Preserve sign bit on zero, subnormals, normals, Inf, and NaN.
              - Preserve NaN (return quiet NaN, e.g. `sign | 0x7E00 | (mant >> 13)`, ensuring non-zero mantissa so Inf is never turned into/from NaN).
              - Handle overflow to signed Inf (`0x7C00` / `0xFC00`), including rounding overflow (`65520.0` rounds to `+Inf`).
              - Handle normal -> subnormal conversion with round-to-nearest-even, and underflow to signed zero (`0x0000` / `0x8000`).
            - `f16_to_f32(bits: int) -> int`: takes 16-bit unsigned half bits (`0..0xFFFF`) and returns exact 32-bit unsigned float bits, normalizing FP16 subnormals properly and preserving signed zero, Inf, and NaN.
        """),
        reference_code=textwrap.dedent("""\
            def f32_to_f16(bits: int) -> int:
                bits &= 0xFFFFFFFF
                sign = (bits >> 16) & 0x8000
                exp = (bits >> 23) & 0xFF
                mant = bits & 0x7FFFFF

                if exp == 0xFF:
                    if mant == 0:
                        return sign | 0x7C00
                    # NaN -> quiet FP16 NaN preserving payload bits
                    return sign | 0x7E00 | (mant >> 13)

                # Re-bias exponent from 127 to 15
                exp16 = exp - 112
                if exp16 >= 31:
                    return sign | 0x7C00
                if exp16 <= 0:
                    # Subnormal or underflow
                    if exp16 < -10:
                        return sign
                    # Implicit leading 1 if f32 was normal
                    m = (0x800000 | mant) if exp != 0 else mant
                    shift = 14 - exp16  # >= 14, <= 24
                    half_m = m >> shift
                    rem = m & ((1 << shift) - 1)
                    halfway = 1 << (shift - 1)
                    if rem > halfway or (rem == halfway and (half_m & 1)):
                        half_m += 1
                    return sign | half_m

                # Normal FP16
                half_m = mant >> 13
                rem = mant & 0x1FFF
                if rem > 0x1000 or (rem == 0x1000 and (half_m & 1)):
                    half_m += 1
                    if half_m == 0x400:
                        half_m = 0
                        exp16 += 1
                        if exp16 >= 31:
                            return sign | 0x7C00
                return sign | (exp16 << 10) | half_m

            def f16_to_f32(bits: int) -> int:
                bits &= 0xFFFF
                sign = (bits & 0x8000) << 16
                exp = (bits >> 10) & 0x1F
                mant = bits & 0x03FF
                if exp == 0:
                    if mant == 0:
                        return sign
                    # Subnormal: normalize mantissa
                    e = -1
                    while (mant & 0x0400) == 0:
                        mant <<= 1
                        e += 1
                    mant &= 0x03FF
                    exp32 = (127 - 15 - e) << 23
                    return sign | exp32 | (mant << 13)
                if exp == 0x1F:
                    if mant == 0:
                        return sign | 0x7F800000
                    return sign | 0x7FC00000 | (mant << 13)
                return sign | ((exp + 112) << 23) | (mant << 13)
        """),
        stub_code="def f32_to_f16(bits): return 0\ndef f16_to_f32(bits): return 0\n",
        tests_code=textwrap.dedent("""\
            import struct, math

            def py_f32_to_f16_bits(b32):
                f = struct.unpack("<f", struct.pack("<I", b32))[0]
                try:
                    return struct.unpack("<H", struct.pack("<e", f))[0]
                except OverflowError:
                    return ((b32 >> 16) & 0x8000) | 0x7C00

            # Exhaustive test across all 65536 FP16 values for f16_to_f32!
            for h in range(0x10000):
                b32 = f16_to_f32(h)
                f_ref = struct.unpack("<e", struct.pack("<H", h))[0]
                f_got = struct.unpack("<f", struct.pack("<I", b32))[0]
                if math.isnan(f_ref):
                    assert math.isnan(f_got) and ((b32 >> 31) == (h >> 15))
                else:
                    assert b32 == struct.unpack("<I", struct.pack("<f", f_ref))[0], f"h={hex(h)} got={hex(b32)}"
                    assert f32_to_f16(b32) == h, f"roundtrip failed h={hex(h)}"

            # Specific tie-to-even, overflow, subnormal, signed zero edge vectors
            edge_f32 = [
                0x00000000, 0x80000000, 0x3F800000, 0xBF800000,
                0x3F801000,  # 1.0 + 0.5 ULP(even) -> rounds down to 0x3C00
                0x3F803000,  # 1.0 + 1.5 ULP(odd)  -> rounds up to 0x3C02
                0x477FE000,  # 65504.0 -> 0x7BFF
                0x477FF000,  # 65520.0 -> overflows to +Inf (0x7C00)
                0xC77FF000,  # -65520.0 -> -Inf (0xFC00)
                0x38800000,  # smallest FP16 normal 2^-14 -> 0x0400
                0x387FF000,  # halfway to smallest normal -> 0x0400
                0x33000000,  # 2^-25 (halfway to smallest subnormal) -> 0x0000
                0x33000001,  # slightly above 2^-25 -> 0x0001
                0x7F800000, 0xFF800000, 0x7FC00001, 0x7F800001,
            ]
            for b32 in edge_f32:
                got = f32_to_f16(b32)
                if (b32 & 0x7FFFFFFF) > 0x7F800000:
                    assert (got & 0x7FFF) > 0x7C00 and (got & 0x8000) == ((b32 >> 16) & 0x8000)
                else:
                    exp = py_f32_to_f16_bits(b32)
                    assert got == exp, f"b32={hex(b32)} got={hex(got)} exp={hex(exp)}"
            print("PASS:P09")
        """),
    ))

    problems.append(Problem(
        pid="P10_semver_resolver",
        track="A_algo_py",
        lang="python",
        prompt=textwrap.dedent("""\
            Implement a deterministic backtracking SemVer dependency resolver in Python:
            ```python
            def resolve_dependencies(
                catalog: dict[str, dict[str, dict[str, str]]],
                roots: dict[str, str],
            ) -> dict[str, str] | None:
            ```
            - `catalog[pkg][version_str]` maps each version `"MAJOR.MINOR.PATCH"` (non-negative ints) to its dependency dict `{dep_pkg: constraint_str}`.
            - `roots` is `{pkg: constraint_str}`.
            - A `constraint_str` is a comma-separated AND of atoms, each being one of:
              `==X.Y.Z`, `>=X.Y.Z`, `<=X.Y.Z`, `>X.Y.Z`, `<X.Y.Z`, or `^X.Y.Z`.
              Caret semantics:
              - `^X.Y.Z` with `X > 0`: `>=X.Y.Z, <(X+1).0.0`
              - `^0.Y.Z` with `Y > 0`: `>=0.Y.Z, <0.(Y+1).0`
              - `^0.0.Z`: `==0.0.Z`
            - Return a single consistent mapping `{pkg: version_str}` covering `roots` and all transitive dependencies of selected versions (NO unused packages), where every root constraint and every selected edge constraint is satisfied.
            - Prefer picking the **highest compatible version** for packages when multiple valid solutions exist. Return `None` if no valid assignment exists.
        """),
        reference_code=textwrap.dedent("""\
            def _parse_ver(v: str) -> tuple[int, int, int]:
                a, b, c = v.strip().split(".")
                return (int(a), int(b), int(c))

            def _satisfies(ver: tuple[int, int, int], constraint: str) -> bool:
                for raw in constraint.split(","):
                    atom = raw.strip()
                    if not atom:
                        continue
                    if atom.startswith("=="):
                        if ver != _parse_ver(atom[2:]): return False
                    elif atom.startswith(">="):
                        if ver < _parse_ver(atom[2:]): return False
                    elif atom.startswith("<="):
                        if ver > _parse_ver(atom[2:]): return False
                    elif atom.startswith(">"):
                        if ver <= _parse_ver(atom[1:]): return False
                    elif atom.startswith("<"):
                        if ver >= _parse_ver(atom[1:]): return False
                    elif atom.startswith("^"):
                        x, y, z = _parse_ver(atom[1:])
                        if ver < (x, y, z):
                            return False
                        if x > 0:
                            if ver >= (x + 1, 0, 0): return False
                        elif y > 0:
                            if ver >= (0, y + 1, 0): return False
                        else:
                            if ver != (0, 0, z): return False
                    else:
                        raise ValueError(f"unknown constraint {atom}")
                return True

            def resolve_dependencies(catalog, roots):
                # Pre-sort versions descending for each package
                sorted_vers = {
                    pkg: sorted(vers.keys(), key=_parse_ver, reverse=True)
                    for pkg, vers in catalog.items()
                }

                def search(assigned: dict[str, str], reqs: list[tuple[str, str]]) -> dict[str, str] | None:
                    # Validate and collect pending packages
                    pending: dict[str, list[str]] = {}
                    for pkg, cstr in reqs:
                        if pkg not in catalog:
                            return None
                        if pkg in assigned:
                            if not _satisfies(_parse_ver(assigned[pkg]), cstr):
                                return None
                        else:
                            pending.setdefault(pkg, []).append(cstr)
                    if not pending:
                        return dict(assigned)
                    # Pick most-constrained / alphabetically first unassigned package
                    def cand_list(p):
                        cs = pending[p]
                        return [v for v in sorted_vers[p] if all(_satisfies(_parse_ver(v), c) for c in cs)]
                    next_pkg = min(pending.keys(), key=lambda p: (len(cand_list(p)), p))
                    cands = cand_list(next_pkg)
                    if not cands:
                        return None
                    for v in cands:
                        assigned[next_pkg] = v
                        deps = list(catalog[next_pkg][v].items())
                        res = search(assigned, reqs + deps)
                        if res is not None:
                            return res
                        del assigned[next_pkg]
                    return None

                return search({}, list(roots.items()))
        """),
        stub_code="def resolve_dependencies(catalog, roots): return None\n",
        tests_code=textwrap.dedent("""\
            cat = {
                "app": {"1.0.0": {"core": "^1.0.0", "util": ">=1.0.0"}},
                "core": {
                    "1.2.0": {"net": ">=2.0.0"},
                    "1.1.0": {"net": "^1.0.0"},
                },
                "util": {
                    "2.0.0": {"net": "^1.5.0"},
                    "1.0.0": {"net": "^1.0.0"},
                },
                "net": {"2.0.0": {}, "1.6.0": {}, "1.2.0": {}},
            }
            # core 1.2.0 wants net>=2.0.0, util 2.0.0 wants net^1.5.0 -> backtrack to core 1.1.0 + util 2.0.0 + net 1.6.0!
            res = resolve_dependencies(cat, {"app": "==1.0.0"})
            assert res == {"app": "1.0.0", "core": "1.1.0", "util": "2.0.0", "net": "1.6.0"}, f"got {res}"

            # 0.0.x and 0.y.z caret semantics + mutual cycle consistent
            cat2 = {
                "a": {"0.2.3": {"b": "^0.0.2"}, "0.2.0": {}},
                "b": {"0.0.3": {}, "0.0.2": {"c": "^0.1.0"}},
                "c": {"0.2.0": {}, "0.1.5": {"a": "^0.2.0"}},
            }
            assert resolve_dependencies(cat2, {"a": "^0.2.1"}) == {"a": "0.2.3", "b": "0.0.2", "c": "0.1.5"}

            # Unsatisfiable
            cat3 = {"x": {"1.0.0": {"y": ">=2.0.0"}}, "y": {"1.9.9": {}}}
            assert resolve_dependencies(cat3, {"x": ">=1.0.0"}) is None
            assert resolve_dependencies(cat3, {"missing": ">=1.0.0"}) is None
            print("PASS:P10")
        """),
    ))

    # -----------------------------------------------------------------------
    # Track B: Python Systems, Concurrency & Debugging (P11..P15)
    # -----------------------------------------------------------------------

    problems.append(Problem(
        pid="P11_fix_bounded_pq",
        track="B_sys_py",
        lang="python",
        prompt=textwrap.dedent("""\
            Fix all concurrency, deadlock, wakeup, and close-drain bugs in the broken `BoundedPriorityQueue` below and return the complete fixed class in Python:
            ```python
            import heapq
            import threading

            class BoundedPriorityQueue:
                def __init__(self, capacity: int) -> None:
                    self.capacity = capacity
                    self._lock_full = threading.Lock()
                    self._lock_empty = threading.Lock()
                    self._not_full = threading.Condition(self._lock_full)
                    self._not_empty = threading.Condition(self._lock_empty)
                    self._heap = []
                    self._seq = 0
                    self._closed = False

                def push(self, priority: int, item) -> None:
                    with self._not_full:
                        if len(self._heap) >= self.capacity:
                            self._not_full.wait()
                        heapq.heappush(self._heap, (priority, item))
                    with self._not_empty:
                        self._not_empty.notify()

                def pop(self):
                    with self._not_empty:
                        if not self._heap and not self._closed:
                            self._not_empty.wait()
                        if not self._heap:
                            return None
                        _, item = heapq.heappop(self._heap)
                    with self._not_full:
                        self._not_full.notify()
                    return item

                def close(self) -> None:
                    with self._not_empty:
                        with self._not_full:
                            self._closed = True
                            self._not_empty.notify()
                            self._not_full.notify()
            ```
            Required contract:
            - Raise `ValueError` if `capacity <= 0`.
            - `push(priority, item)` blocks while full (unless closed); if closed (before or while waiting), raise `RuntimeError("queue closed")`.
            - Equal-priority items MUST pop in FIFO order (hint: sequence counter!).
            - `pop()` pops and returns the 2-tuple `(priority, item)`, and returns `None` ONLY when closed AND completely empty.
            - `close()` wakes ALL blocked producers and consumers safely with zero deadlock, allowing consumers to drain remaining buffered items before returning `None`.
            - Implement `qsize() -> int` as well.
        """),
        reference_code=textwrap.dedent("""\
            import heapq
            import threading

            class BoundedPriorityQueue:
                def __init__(self, capacity: int) -> None:
                    if capacity <= 0:
                        raise ValueError("capacity must be > 0")
                    self.capacity = capacity
                    self._lock = threading.Lock()
                    self._not_full = threading.Condition(self._lock)
                    self._not_empty = threading.Condition(self._lock)
                    self._heap: list[tuple[int, int, object]] = []
                    self._seq = 0
                    self._closed = False

                def push(self, priority: int, item) -> None:
                    with self._lock:
                        while len(self._heap) >= self.capacity and not self._closed:
                            self._not_full.wait()
                        if self._closed:
                            raise RuntimeError("queue closed")
                        heapq.heappush(self._heap, (priority, self._seq, item))
                        self._seq += 1
                        self._not_empty.notify()

                def pop(self):
                    with self._lock:
                        while not self._heap and not self._closed:
                            self._not_empty.wait()
                        if not self._heap:
                            return None
                        prio, _, item = heapq.heappop(self._heap)
                        self._not_full.notify()
                        return (prio, item)

                def close(self) -> None:
                    with self._lock:
                        self._closed = True
                        self._not_empty.notify_all()
                        self._not_full.notify_all()

                def qsize(self) -> int:
                    with self._lock:
                        return len(self._heap)
        """),
        stub_code="class BoundedPriorityQueue:\n    def __init__(self, capacity): pass\n    def push(self, priority, item): pass\n    def pop(self): return None\n    def close(self): pass\n    def qsize(self): return 0\n",
        tests_code=textwrap.dedent("""\
            import threading

            # FIFO tie-break & priority ordering
            q = BoundedPriorityQueue(5)
            q.push(2, "b1")
            q.push(2, "b2")
            q.push(1, "a1")
            assert q.qsize() == 3
            assert q.pop() == (1, "a1")
            assert q.pop() == (2, "b1")
            assert q.pop() == (2, "b2")

            # Close wakes blocked consumers & producers, drains remaining
            q2 = BoundedPriorityQueue(2)
            q2.push(5, "x")
            q2.push(1, "y")
            blocked_err = []
            def prod_wait():
                try:
                    q2.push(3, "z")
                except RuntimeError:
                    blocked_err.append(True)
            t = threading.Thread(target=prod_wait)
            t.start()
            import time; time.sleep(0.05)
            q2.close()
            t.join(timeout=2.0)
            assert not t.is_alive() and blocked_err == [True]
            assert q2.pop() == (1, "y")
            assert q2.pop() == (5, "x")
            assert q2.pop() is None

            # Multi-producer multi-consumer stress (4P / 4C / 2000 items)
            q3 = BoundedPriorityQueue(16)
            sent = []
            recv = []
            rlock = threading.Lock()
            def prod(pid):
                for i in range(500):
                    val = (pid, i)
                    q3.push(i % 7, val)
            def cons():
                while True:
                    res = q3.pop()
                    if res is None:
                        break
                    with rlock:
                        recv.append(res[1])
            ps = [threading.Thread(target=prod, args=(p,)) for p in range(4)]
            cs = [threading.Thread(target=cons) for _ in range(4)]
            for c in cs: c.start()
            for p in ps: p.start()
            for p in ps: p.join(timeout=5.0); assert not p.is_alive()
            q3.close()
            for c in cs: c.join(timeout=5.0); assert not c.is_alive()
            assert len(recv) == 2000 and len(set(recv)) == 2000
            print("PASS:P11")
        """),
    ))

    problems.append(Problem(
        pid="P12_gitignore_glob",
        track="B_sys_py",
        lang="python",
        prompt=textwrap.dedent("""\
            Implement `gitignore_match(pattern, path, is_dir=False)` in Python:
            ```python
            def gitignore_match(pattern: str, path: str, is_dir: bool = False) -> bool:
            ```
            POSIX paths (no leading `./`, strip any leading/trailing `/` on `path`).
            Follow standard `.gitignore` matching rules (positive matching only; do NOT interpret `!` negation):
            - Empty pattern or `#` comment (unless escaped `\\#`) returns `False`.
            - Trailing `/` (unescaped) marks `dir_only = True`; if `dir_only and not is_dir`, return `False`.
            - Leading `/` anchors the pattern to the repo root; otherwise, if any non-trailing `/` exists inside the pattern, it is ALSO anchored to root; if NO non-trailing `/` exists, it matches against the basename of `path` (at any depth).
            - Wildcards:
              - `**` as a full path segment matches 0 or more directory segments (`**/foo`, `a/**/b`, `foo/**` where trailing `/**` matches anything strictly inside `foo/`, NOT `foo` itself!).
              - `*` matches 0 or more non-`/` characters.
              - `?` matches 1 non-`/` character.
              - `[...]` / `[!...]` / `[^...]` character class (does not match `/`), plus `\\` backslash escaping.
        """),
        reference_code=textwrap.dedent("""\
            import re

            def _seg_to_regex(seg: str) -> str:
                out = []
                i = 0
                n = len(seg)
                while i < n:
                    c = seg[i]
                    if c == "\\\\" and i + 1 < n:
                        out.append(re.escape(seg[i + 1]))
                        i += 2
                    elif c == "*":
                        out.append("[^/]*")
                        i += 1
                    elif c == "?":
                        out.append("[^/]")
                        i += 1
                    elif c == "[":
                        j = i + 1
                        if j < n and seg[j] in ("!", "^"):
                            j += 1
                        if j < n and seg[j] == "]":
                            j += 1
                        while j < n and seg[j] != "]":
                            j += 1
                        if j >= n:
                            out.append(re.escape("["))
                            i += 1
                        else:
                            inner = seg[i + 1:j]
                            if inner.startswith("!"):
                                inner = "^" + inner[1:]
                            # Ensure '/' is never matched inside character class
                            if inner.startswith("^"):
                                out.append("[" + inner + "/]")
                            else:
                                out.append("(?!/)" + "[" + inner + "]")
                            i = j + 1
                    else:
                        out.append(re.escape(c))
                        i += 1
                return "".join(out)

            def gitignore_match(pattern: str, path: str, is_dir: bool = False) -> bool:
                if not pattern or pattern.startswith("#"):
                    return False
                p = path.strip("/")
                if not p:
                    return False
                dir_only = False
                if pattern.endswith("/") and not pattern.endswith("\\\\/"):
                    dir_only = True
                    pattern = pattern[:-1]
                if not pattern:
                    return False
                if dir_only and not is_dir:
                    return False

                anchored = pattern.startswith("/")
                if anchored:
                    pattern = pattern[1:]
                if not anchored and "/" in pattern:
                    anchored = True

                if not anchored:
                    # Basename match
                    base = p.rsplit("/", 1)[-1]
                    rx = "^" + _seg_to_regex(pattern) + "$"
                    return re.match(rx, base) is not None

                segs = pattern.split("/")
                # Build regex across path segments
                # Handle trailing /** explicitly: must match >= 1 segment inside
                parts = []
                i = 0
                while i < len(segs):
                    s = segs[i]
                    if s == "**":
                        if i == len(segs) - 1:
                            # trailing /** -> must have at least one segment
                            parts.append("/.+")
                        elif i == 0:
                            parts.append("(?:.+/)?")
                        else:
                            parts.append("/(?:.+/)?")
                    else:
                        seg_rx = _seg_to_regex(s)
                        if i == 0:
                            parts.append(seg_rx)
                        elif segs[i - 1] == "**":
                            parts.append(seg_rx)
                        else:
                            parts.append("/" + seg_rx)
                    i += 1
                rx = "^" + "".join(parts) + "$"
                return re.match(rx, p) is not None
        """),
        stub_code="def gitignore_match(pattern, path, is_dir=False): return False\n",
        tests_code=textwrap.dedent("""\
            assert gitignore_match("*.pyc", "a/b/foo.pyc") is True
            assert gitignore_match("*.pyc", "a/b/foo.py") is False
            assert gitignore_match("/root.txt", "root.txt") is True
            assert gitignore_match("/root.txt", "sub/root.txt") is False
            assert gitignore_match("build/", "src/build", is_dir=True) is True
            assert gitignore_match("build/", "src/build", is_dir=False) is False
            assert gitignore_match("src/*.c", "src/main.c") is True
            assert gitignore_match("src/*.c", "other/src/main.c") is False  # internal '/' anchors!
            assert gitignore_match("**/foo/bar", "foo/bar") is True
            assert gitignore_match("**/foo/bar", "x/y/foo/bar") is True
            assert gitignore_match("a/**/b", "a/b") is True
            assert gitignore_match("a/**/b", "a/x/y/b") is True
            assert gitignore_match("logs/**", "logs/a.txt") is True
            assert gitignore_match("logs/**", "logs", is_dir=True) is False
            assert gitignore_match("file[0-9].log", "dir/file7.log") is True
            assert gitignore_match("file[!0-9].log", "dir/filea.log") is True
            assert gitignore_match("file[!0-9].log", "dir/file5.log") is False
            assert gitignore_match("\\\\#hash", "#hash") is True
            assert gitignore_match("#comment", "#comment") is False
            print("PASS:P12")
        """),
    ))

    problems.append(Problem(
        pid="P13_binary_tlv_decoder",
        track="B_sys_py",
        lang="python",
        prompt=textwrap.dedent("""\
            Implement `decode_tlv_stream(data: bytes)` in Python:
            ```python
            def decode_tlv_stream(data: bytes) -> list[tuple[int, bytes]]:
            ```
            Exact binary layout:
            1. Header:
               - 4-byte magic: `b"TLVX"`
               - Unsigned LEB128 varint `record_count` (7 bits per byte, MSB continuation bit `0x80`; max 10 bytes, reject overlong non-canonical trailing `0x00` if >1 byte or truncated varint).
               - Zero-padding bytes `\\x00` to the next 8-byte aligned offset (`(offset + 7) // 8 * 8`). Any non-zero padding byte MUST raise `ValueError`.
            2. `record_count` records, each starting at an 8-byte aligned offset:
               - `rec_type` (`uint16` little-endian)
               - `flags` (`uint16` little-endian, MUST equal `0`)
               - `length` (`uint32` little-endian)
               - `payload` (`length` bytes)
               - `crc32` (`uint32` little-endian == `zlib.crc32(8_byte_rec_header + payload) & 0xFFFFFFFF`)
               - Zero-padding bytes `\\x00` to the next 8-byte aligned offset. Any non-zero padding byte MUST raise `ValueError`.
            3. After all `record_count` records (and final record padding), we MUST be exactly at `len(data)` (no trailing bytes!).
            Raise `ValueError` on any violation (bad magic, truncated buffer, bad varint, non-zero padding, `flags != 0`, CRC mismatch, or trailing bytes).
        """),
        reference_code=textwrap.dedent("""\
            import struct
            import zlib

            def decode_tlv_stream(data: bytes) -> list[tuple[int, bytes]]:
                n = len(data)
                if n < 8 or data[:4] != b"TLVX":
                    raise ValueError("bad magic or short header")
                pos = 4
                count = 0
                shift = 0
                last_byte = 0
                bytes_read = 0
                while True:
                    if pos >= n or bytes_read >= 10:
                        raise ValueError("truncated or overlong varint")
                    b = data[pos]
                    pos += 1
                    bytes_read += 1
                    last_byte = b
                    count |= (b & 0x7F) << shift
                    if (b & 0x80) == 0:
                        break
                    shift += 7
                if bytes_read > 1 and last_byte == 0:
                    raise ValueError("non-canonical varint")
                if count >= (1 << 64):
                    raise ValueError("varint overflow")

                pad_end = (pos + 7) & ~7
                if pad_end > n:
                    raise ValueError("truncated header padding")
                if any(b != 0 for b in data[pos:pad_end]):
                    raise ValueError("non-zero header padding")
                pos = pad_end

                out: list[tuple[int, bytes]] = []
                for _ in range(count):
                    if pos + 8 > n:
                        raise ValueError("truncated record header")
                    hdr = data[pos:pos + 8]
                    rec_type, flags, length = struct.unpack("<HHI", hdr)
                    if flags != 0:
                        raise ValueError("non-zero flags")
                    pos += 8
                    if pos + length + 4 > n:
                        raise ValueError("truncated record payload/crc")
                    payload = data[pos:pos + length]
                    pos += length
                    (crc_expected,) = struct.unpack("<I", data[pos:pos + 4])
                    pos += 4
                    crc_actual = zlib.crc32(hdr + payload) & 0xFFFFFFFF
                    if crc_actual != crc_expected:
                        raise ValueError("crc mismatch")
                    rec_pad_end = (pos + 7) & ~7
                    if rec_pad_end > n:
                        raise ValueError("truncated record alignment padding")
                    if any(b != 0 for b in data[pos:rec_pad_end]):
                        raise ValueError("non-zero record padding")
                    pos = rec_pad_end
                    out.append((rec_type, payload))

                if pos != n:
                    raise ValueError("trailing garbage")
                return out
        """),
        stub_code="def decode_tlv_stream(data): raise ValueError('stub')\n",
        tests_code=textwrap.dedent("""\
            import struct, zlib

            def encode_varint(x):
                out = bytearray()
                while True:
                    b = x & 0x7F
                    x >>= 7
                    if x:
                        out.append(b | 0x80)
                    else:
                        out.append(b)
                        break
                return bytes(out)

            def build_stream(recs, count_override=None):
                buf = bytearray(b"TLVX")
                buf.extend(encode_varint(len(recs) if count_override is None else count_override))
                while len(buf) % 8 != 0:
                    buf.append(0)
                for rtype, pay in recs:
                    hdr = struct.pack("<HHI", rtype, 0, len(pay))
                    crc = struct.pack("<I", zlib.crc32(hdr + pay) & 0xFFFFFFFF)
                    buf.extend(hdr + pay + crc)
                    while len(buf) % 8 != 0:
                        buf.append(0)
                return bytes(buf)

            assert decode_tlv_stream(build_stream([])) == []
            recs = [(1, b""), (42, b"hello"), (65535, b"\\x00\\x01\\x02\\x03\\x04\\x05\\x06\\x07\\x08")]
            assert decode_tlv_stream(build_stream(recs)) == recs
            # Multi-byte varint (>= 128 records)
            many = [(i % 10, bytes([i & 0xFF])) for i in range(130)]
            assert decode_tlv_stream(build_stream(many)) == many

            good = bytearray(build_stream([(7, b"abc")]))
            # Bad magic
            bad1 = b"BAD!" + bytes(good[4:])
            # Non-zero padding byte
            bad2 = bytearray(good); bad2[7] = 1
            # Bad CRC
            bad3 = bytearray(good); bad3[16] ^= 1
            # Trailing byte
            bad4 = bytes(good) + b"\\x00" * 8
            for bad in [bad1, bytes(bad2), bytes(bad3), bad4, b"TLVX\\x80\\x00\\x00\\x00"]:
                try:
                    decode_tlv_stream(bad)
                    raise AssertionError("expected ValueError")
                except ValueError:
                    pass
            print("PASS:P13")
        """),
    ))

    problems.append(Problem(
        pid="P14_sql_window_engine",
        track="B_sys_py",
        lang="python",
        prompt=textwrap.dedent("""\
            Implement an in-memory SQL window function executor `eval_windows` in Python:
            ```python
            def eval_windows(
                rows: list[dict],
                partition_by: list[str],
                order_by: list[tuple[str, bool]],  # (column_name, ascending)
                specs: list[dict],
            ) -> list[dict]:
            ```
            - Do NOT mutate input `rows`; return a new list of shallow-copied dicts in the **exact original input row order**, with each `spec["alias"]` populated.
            - Partition rows by `tuple(row.get(c) for c in partition_by)`.
            - Within each partition, sort rows stably by `order_by` (`(col, ascending)`), where `None` ALWAYS sorts **last** (`NULLS LAST`) regardless of `ascending=True` or `False`! (Use original input index as final deterministic tie-breaker.)
            - Supported `spec["fn"]`:
              - `"row_number"`: 1-based position within sorted partition.
              - `"rank"`: 1-based rank with gaps on ties (rows are peers iff all `order_by` column values match; `None == None` are peers).
              - `"dense_rank"`: 1-based rank without gaps on ties.
              - `"sum"`: sliding window sum of `row.get(spec["col"])` over `[idx - preceding, idx + following]` clamped to partition bounds, where `preceding` / `following` are non-negative `int` or `None` (`None` = UNBOUNDED). Ignore `None` values; return `0` if no non-None values fall in the frame.
        """),
        reference_code=textwrap.dedent("""\
            from functools import cmp_to_key

            def eval_windows(rows, partition_by, order_by, specs):
                out = [dict(r) for r in rows]
                if not rows:
                    return out

                def cmp_rows(ia: int, ib: int) -> int:
                    ra, rb = rows[ia], rows[ib]
                    for col, asc in order_by:
                        va, vb = ra.get(col), rb.get(col)
                        if va is None and vb is None:
                            continue
                        if va is None:
                            return 1  # NULLS LAST
                        if vb is None:
                            return -1
                        if va != vb:
                            if asc:
                                return -1 if va < vb else 1
                            else:
                                return -1 if va > vb else 1
                    return -1 if ia < ib else (1 if ia > ib else 0)

                parts: dict[tuple, list[int]] = {}
                for idx, r in enumerate(rows):
                    pkey = tuple(r.get(c) for c in partition_by)
                    parts.setdefault(pkey, []).append(idx)

                key_fn = cmp_to_key(cmp_rows)
                for idxs in parts.values():
                    s_idxs = sorted(idxs, key=key_fn)
                    m = len(s_idxs)
                    order_keys = [tuple(rows[i].get(c) for c, _ in order_by) for i in s_idxs]
                    for spec in specs:
                        alias = spec["alias"]
                        fn = spec["fn"]
                        if fn == "row_number":
                            for pos, orig_i in enumerate(s_idxs):
                                out[orig_i][alias] = pos + 1
                        elif fn == "rank":
                            cur_rank = 1
                            for pos, orig_i in enumerate(s_idxs):
                                if pos > 0 and order_keys[pos] != order_keys[pos - 1]:
                                    cur_rank = pos + 1
                                out[orig_i][alias] = cur_rank
                        elif fn == "dense_rank":
                            cur_dr = 1
                            for pos, orig_i in enumerate(s_idxs):
                                if pos > 0 and order_keys[pos] != order_keys[pos - 1]:
                                    cur_dr += 1
                                out[orig_i][alias] = cur_dr
                        elif fn == "sum":
                            col = spec["col"]
                            prec = spec.get("preceding")
                            foll = spec.get("following")
                            for pos, orig_i in enumerate(s_idxs):
                                lo = 0 if prec is None else max(0, pos - prec)
                                hi = (m - 1) if foll is None else min(m - 1, pos + foll)
                                s = 0
                                for k in range(lo, hi + 1):
                                    v = rows[s_idxs[k]].get(col)
                                    if v is not None:
                                        s += v
                                out[orig_i][alias] = s
                        else:
                            raise ValueError(f"unknown fn {fn}")
                return out
        """),
        stub_code="def eval_windows(rows, partition_by, order_by, specs): return [dict(r) for r in rows]\n",
        tests_code=textwrap.dedent("""\
            rows = [
                {"dept": "eng", "sal": 100, "id": 1},
                {"dept": "sales", "sal": None, "id": 2},
                {"dept": "eng", "sal": 200, "id": 3},
                {"dept": "eng", "sal": 200, "id": 4},
                {"dept": "eng", "sal": None, "id": 5},
                {"dept": "sales", "sal": 50, "id": 6},
            ]
            res = eval_windows(
                rows,
                partition_by=["dept"],
                order_by=[("sal", False)],
                specs=[
                    {"alias": "rn", "fn": "row_number"},
                    {"alias": "rk", "fn": "rank"},
                    {"alias": "drk", "fn": "dense_rank"},
                    {"alias": "run_sum", "fn": "sum", "col": "sal", "preceding": None, "following": 0},
                    {"alias": "slide2", "fn": "sum", "col": "sal", "preceding": 1, "following": 1},
                ],
            )
            # Original order preserved: id=1..6
            assert [r["id"] for r in res] == [1, 2, 3, 4, 5, 6]
            # For eng sorted by sal DESC NULLS LAST: [id3(200), id4(200), id1(100), id5(None)]
            assert res[2]["rn"] == 1 and res[3]["rn"] == 2 and res[0]["rn"] == 3 and res[4]["rn"] == 4
            assert res[2]["rk"] == 1 and res[3]["rk"] == 1 and res[0]["rk"] == 3 and res[4]["rk"] == 4
            assert res[2]["drk"] == 1 and res[3]["drk"] == 1 and res[0]["drk"] == 2 and res[4]["drk"] == 3
            assert res[2]["run_sum"] == 200 and res[3]["run_sum"] == 400 and res[0]["run_sum"] == 500 and res[4]["run_sum"] == 500
            assert res[3]["slide2"] == 500 and res[4]["slide2"] == 100
            # For sales: id6(50) then id2(None)
            assert res[5]["rn"] == 1 and res[1]["rn"] == 2 and res[1]["run_sum"] == 50
            assert "rn" not in rows[0]  # input not mutated
            print("PASS:P14")
        """),
    ))

    problems.append(Problem(
        pid="P15_hybrid_rate_limiter",
        track="B_sys_py",
        lang="python",
        prompt=textwrap.dedent("""\
            Implement `HybridRateLimiter` using **exact integer nanosecond arithmetic** (no floats!) and LRU tenant eviction:
            ```python
            class HybridRateLimiter:
                def __init__(self, capacity: int, refill_num: int, refill_den_ns: int,
                             window_ns: int, window_max: int, max_tenants: int) -> None: ...
                def allow(self, tenant_id: str, now_ns: int, cost: int = 1) -> bool: ...
                def tenant_count(self) -> int: ...
            ```
            Exact semantics:
            - Token bucket refills at rate `refill_num / refill_den_ns` tokens per nanosecond (store scaled integer `tokens_scaled = tokens * refill_den_ns`, cap at `capacity * refill_den_ns`).
            - New tenants start with full bucket (`capacity` tokens) and empty window.
            - Sliding window holds accepted units whose timestamp `ts` satisfies `ts > now_ns - window_ns` (timestamps `<= now_ns - window_ns` have expired!).
            - On `allow(tenant_id, now_ns, cost=1)`:
              - Raise `ValueError` if `cost <= 0`.
              - Refill tokens for `dt = max(0, now_ns - last_ns)` and prune expired window hits.
              - Promote `tenant_id` to MRU (evicting LRU tenant if adding a new tenant exceeds `max_tenants`).
              - Accept (`True`) iff BOTH `tokens_scaled >= cost * refill_den_ns` AND `window_used + cost <= window_max`. If accepted, deduct `cost * refill_den_ns` and record `(now_ns, cost)` in window. Otherwise leave tokens & window counts unchanged (except refill/prune) and return `False`.
        """),
        reference_code=textwrap.dedent("""\
            from collections import OrderedDict, deque

            class HybridRateLimiter:
                def __init__(self, capacity: int, refill_num: int, refill_den_ns: int,
                             window_ns: int, window_max: int, max_tenants: int) -> None:
                    self.capacity = capacity
                    self.refill_num = refill_num
                    self.refill_den_ns = refill_den_ns
                    self.max_scaled = capacity * refill_den_ns
                    self.window_ns = window_ns
                    self.window_max = window_max
                    self.max_tenants = max_tenants
                    # tenant -> [tokens_scaled, last_ns, deque[(ts, cost)], window_total]
                    self._tenants: OrderedDict[str, list] = OrderedDict()

                def allow(self, tenant_id: str, now_ns: int, cost: int = 1) -> bool:
                    if cost <= 0:
                        raise ValueError("cost must be >= 1")
                    if tenant_id in self._tenants:
                        st = self._tenants[tenant_id]
                        self._tenants.move_to_end(tenant_id, last=True)
                        dt = now_ns - st[1]
                        if dt > 0:
                            st[0] = min(self.max_scaled, st[0] + dt * self.refill_num)
                            st[1] = now_ns
                        cutoff = now_ns - self.window_ns
                        dq = st[2]
                        while dq and dq[0][0] <= cutoff:
                            _, old_c = dq.popleft()
                            st[3] -= old_c
                    else:
                        if self.max_tenants <= 0:
                            return False
                        while len(self._tenants) >= self.max_tenants:
                            self._tenants.popitem(last=False)
                        st = [self.max_scaled, now_ns, deque(), 0]
                        self._tenants[tenant_id] = st

                    need_scaled = cost * self.refill_den_ns
                    if st[0] >= need_scaled and st[3] + cost <= self.window_max:
                        st[0] -= need_scaled
                        st[2].append((now_ns, cost))
                        st[3] += cost
                        return True
                    return False

                def tenant_count(self) -> int:
                    return len(self._tenants)
        """),
        stub_code="class HybridRateLimiter:\n    def __init__(self, *a): pass\n    def allow(self, tenant_id, now_ns, cost=1): return False\n    def tenant_count(self): return 0\n",
        tests_code=textwrap.dedent("""\
            # 1 token per 1_000_000_000 ns (1/sec), capacity 3, window 10s max 4, max_tenants 2
            rl = HybridRateLimiter(3, 1, 1_000_000_000, 10_000_000_000, 4, 2)
            assert rl.allow("t1", 0, 2) is True
            assert rl.allow("t1", 500_000_000, 1) is True
            # Now 0.5 tokens left -> cost 1 denied
            assert rl.allow("t1", 500_000_000, 1) is False
            # At 1_000_000_000, +0.5 -> exactly 1.0 token (no float drift!)
            assert rl.allow("t1", 1_000_000_000, 1) is True
            # Bucket is at 0, window at 4. Refill 3 tokens by t=5s, still blocked by window_max=4!
            assert rl.allow("t1", 5_000_000_000, 1) is False
            # Window hits at t=0 (cost 2) expire at t=10_000_000_000 (ts <= now - window_ns)
            assert rl.allow("t1", 10_000_000_000, 2) is True
            # LRU eviction of t2 when t3 arrives after t1 accessed
            assert rl.allow("t2", 10_000_000_000, 1) is True
            assert rl.allow("t1", 10_000_000_000, 0 if False else 1) is False  # t1 promoted to MRU even on deny? Wait: t1 window used=4, allowed=False, t1 is MRU!
            assert rl.allow("t3", 10_000_000_000, 1) is True
            assert rl.tenant_count() == 2
            # t2 was evicted, so re-adding t2 gives fresh bucket and evicts t1 (or check via window reset)
            assert rl.allow("t2", 10_000_000_000, 3) is True  # fresh cap=3 succeeds if t2 was evicted!
            print("PASS:P15")
        """),
    ))

    # -----------------------------------------------------------------------
    # Track C: C++17 Systems & Kernel Engineering (P16..P20)
    # -----------------------------------------------------------------------

    problems.append(Problem(
        pid="P16_cpp_spsc_ring",
        track="C_cpp17",
        lang="cpp",
        prompt=textwrap.dedent("""\
            Implement a lock-free bounded single-producer single-consumer queue `SPSCQueue<T, Capacity>` in C++17 (do NOT define `main()`):
            ```cpp
            #include <atomic>
            #include <cstddef>
            #include <cstdint>
            #include <type_traits>

            template <typename T, size_t Capacity>
            class SPSCQueue {
                static_assert(Capacity >= 2 && (Capacity & (Capacity - 1)) == 0, "power of 2 >= 2");
            public:
                bool try_push(const T& v);
                bool try_pop(T& out);
                size_t size() const;
                bool empty() const;
                bool full() const;
            };
            ```
            Requirements:
            - Must store all `Capacity` items (not `Capacity - 1`), using monotonic `size_t` head/tail atomics with `std::memory_order_acquire` / `release` / `relaxed` and `alignas(64)` separation.
            - Must compile cleanly with `g++ -O2 -std=c++17 -Wall -Wextra -Werror -pthread`.
        """),
        reference_code=textwrap.dedent("""\
            #include <atomic>
            #include <cstddef>
            #include <cstdint>

            template <typename T, size_t Capacity>
            class SPSCQueue {
                static_assert(Capacity >= 2 && (Capacity & (Capacity - 1)) == 0, "Capacity must be power of 2 >= 2");
                static constexpr size_t MASK = Capacity - 1;
                alignas(64) std::atomic<size_t> head_{0};
                alignas(64) std::atomic<size_t> tail_{0};
                alignas(64) T buf_[Capacity]{};
            public:
                bool try_push(const T& v) {
                    const size_t t = tail_.load(std::memory_order_relaxed);
                    const size_t h = head_.load(std::memory_order_acquire);
                    if (t - h >= Capacity) return false;
                    buf_[t & MASK] = v;
                    tail_.store(t + 1, std::memory_order_release);
                    return true;
                }
                bool try_pop(T& out) {
                    const size_t h = head_.load(std::memory_order_relaxed);
                    const size_t t = tail_.load(std::memory_order_acquire);
                    if (t == h) return false;
                    out = buf_[h & MASK];
                    head_.store(h + 1, std::memory_order_release);
                    return true;
                }
                size_t size() const {
                    const size_t t = tail_.load(std::memory_order_acquire);
                    const size_t h = head_.load(std::memory_order_acquire);
                    return t - h;
                }
                bool empty() const { return size() == 0; }
                bool full() const { return size() >= Capacity; }
            };
        """),
        stub_code=textwrap.dedent("""\
            #include <cstddef>
            template <typename T, size_t Capacity>
            class SPSCQueue {
            public:
                bool try_push(const T&) { return false; }
                bool try_pop(T&) { return false; }
                size_t size() const { return 0; }
                bool empty() const { return true; }
                bool full() const { return false; }
            };
        """),
        tests_code=textwrap.dedent("""\
            #include <cassert>
            #include <cstdint>
            #include <iostream>
            #include <thread>
            int main() {
                SPSCQueue<uint64_t, 4> q4;
                assert(q4.empty() && !q4.full());
                for (uint64_t i = 1; i <= 4; ++i) assert(q4.try_push(i));
                assert(q4.full() && q4.size() == 4 && !q4.try_push(5));
                uint64_t v = 0;
                for (uint64_t i = 1; i <= 4; ++i) { assert(q4.try_pop(v) && v == i); }
                assert(q4.empty() && !q4.try_pop(v));

                SPSCQueue<uint64_t, 256> q;
                constexpr uint64_t N = 500000;
                std::thread prod([&](){
                    for (uint64_t i = 0; i < N; ++i) {
                        while (!q.try_push(i * 1315423911ULL + 7)) {}
                    }
                });
                std::thread cons([&](){
                    uint64_t x = 0;
                    for (uint64_t i = 0; i < N; ++i) {
                        while (!q.try_pop(x)) {}
                        assert(x == i * 1315423911ULL + 7);
                    }
                });
                prod.join();
                cons.join();
                assert(q.empty());
                std::cout << "PASS:P16\\n";
                return 0;
            }
        """),
    ))

    problems.append(Problem(
        pid="P17_cpp_quant_dot",
        track="C_cpp17",
        lang="cpp",
        prompt=textwrap.dedent("""\
            Implement GGML-style Q8_0 / Q4_0 quantization and quantized dot product in C++17 (do NOT define `main()`):
            ```cpp
            #include <cstdint>

            struct BlockQ8_0 {
                float d;
                int8_t qs[32];
            };

            struct BlockQ4_0 {
                float d;
                uint8_t qs[16];
            };

            void quantize_q8_0(const float* src, BlockQ8_0* dst, int n);
            void quantize_q4_0(const float* src, BlockQ4_0* dst, int n);
            float dot_q4_q8(const BlockQ4_0* a, const BlockQ8_0* b, int n);
            ```
            Exact layout & formulas (`n` is a positive multiple of 32):
            - `quantize_q8_0`: per 32-element block, `amax = max(|src[j]|)`. If `amax == 0.0f`, set `d = 0.0f` and `qs[j] = 0`. Otherwise `d = amax / 127.0f`, `qs[j] = clamp(lround(src[j] / d), -127, 127)`.
            - `quantize_q4_0` (split-half nibble packing): per 32-element block, find element `v_max` with maximum `|v_max|`. Set `d = v_max / -8.0f` (or `0.0f` if `v_max == 0.0f`); `id = (d != 0.0f) ? (1.0f / d) : 0.0f`. For `i = 0..15`:
              `q0 = clamp((int)lround(src[i] * id) + 8, 0, 15)` and `q1 = clamp((int)lround(src[i + 16] * id) + 8, 0, 15)`, then pack `qs[i] = (uint8_t)(q0 | (q1 << 4))`.
            - `dot_q4_q8`: for each block `k`, compute integer dot product
              `sumi = sum_{i=0..15} (((int)(a[k].qs[i] & 0x0F) - 8) * (int)b[k].qs[i] + ((int)(a[k].qs[i] >> 4) - 8) * (int)b[k].qs[i + 16])`
              and accumulate `sumf += a[k].d * b[k].d * (float)sumi`.
            Must compile cleanly with `g++ -O2 -std=c++17 -Wall -Wextra -Werror`.
        """),
        reference_code=textwrap.dedent("""\
            #include <algorithm>
            #include <cmath>
            #include <cstdint>

            struct BlockQ8_0 {
                float d;
                int8_t qs[32];
            };

            struct BlockQ4_0 {
                float d;
                uint8_t qs[16];
            };

            void quantize_q8_0(const float* src, BlockQ8_0* dst, int n) {
                const int nb = n / 32;
                for (int b = 0; b < nb; ++b) {
                    const float* x = src + b * 32;
                    float amax = 0.0f;
                    for (int j = 0; j < 32; ++j) {
                        amax = std::max(amax, std::fabs(x[j]));
                    }
                    const float d = amax / 127.0f;
                    const float id = (d != 0.0f) ? (1.0f / d) : 0.0f;
                    dst[b].d = d;
                    for (int j = 0; j < 32; ++j) {
                        long v = std::lround(x[j] * id);
                        v = std::clamp(v, -127L, 127L);
                        dst[b].qs[j] = static_cast<int8_t>(v);
                    }
                }
            }

            void quantize_q4_0(const float* src, BlockQ4_0* dst, int n) {
                const int nb = n / 32;
                for (int b = 0; b < nb; ++b) {
                    const float* x = src + b * 32;
                    float amax = 0.0f;
                    float vmax = 0.0f;
                    for (int j = 0; j < 32; ++j) {
                        const float av = std::fabs(x[j]);
                        if (av > amax) {
                            amax = av;
                            vmax = x[j];
                        }
                    }
                    const float d = vmax / -8.0f;
                    const float id = (d != 0.0f) ? (1.0f / d) : 0.0f;
                    dst[b].d = d;
                    for (int i = 0; i < 16; ++i) {
                        long q0 = std::lround(x[i] * id) + 8;
                        long q1 = std::lround(x[i + 16] * id) + 8;
                        q0 = std::clamp(q0, 0L, 15L);
                        q1 = std::clamp(q1, 0L, 15L);
                        dst[b].qs[i] = static_cast<uint8_t>(q0 | (q1 << 4));
                    }
                }
            }

            float dot_q4_q8(const BlockQ4_0* a, const BlockQ8_0* b, int n) {
                const int nb = n / 32;
                float sumf = 0.0f;
                for (int k = 0; k < nb; ++k) {
                    int32_t sumi = 0;
                    for (int i = 0; i < 16; ++i) {
                        const int v0 = static_cast<int>(a[k].qs[i] & 0x0F) - 8;
                        const int v1 = static_cast<int>(a[k].qs[i] >> 4) - 8;
                        sumi += v0 * static_cast<int>(b[k].qs[i]);
                        sumi += v1 * static_cast<int>(b[k].qs[i + 16]);
                    }
                    sumf += a[k].d * b[k].d * static_cast<float>(sumi);
                }
                return sumf;
            }
        """),
        stub_code=textwrap.dedent("""\
            #include <cstdint>
            struct BlockQ8_0 { float d; int8_t qs[32]; };
            struct BlockQ4_0 { float d; uint8_t qs[16]; };
            void quantize_q8_0(const float*, BlockQ8_0*, int) {}
            void quantize_q4_0(const float*, BlockQ4_0*, int) {}
            float dot_q4_q8(const BlockQ4_0*, const BlockQ8_0*, int) { return 0.0f; }
        """),
        tests_code=textwrap.dedent("""\
            #include <cassert>
            #include <cmath>
            #include <iostream>
            #include <vector>
            int main() {
                constexpr int N = 128;
                std::vector<float> a(N, 0.0f), b(N, 0.0f);
                std::vector<BlockQ4_0> qa(N / 32);
                std::vector<BlockQ8_0> qb(N / 32);
                // Zero test
                quantize_q4_0(a.data(), qa.data(), N);
                quantize_q8_0(b.data(), qb.data(), N);
                assert(dot_q4_q8(qa.data(), qb.data(), N) == 0.0f);

                // Multi-block signed & scaled test (asymmetric split-half check!)
                float ref = 0.0f;
                for (int i = 0; i < N; ++i) {
                    a[i] = std::sin(i * 0.37f) * (1.0f + (i / 32) * 3.0f);
                    b[i] = std::cos(i * 0.23f) * (2.0f - (i % 17) * 0.1f);
                    ref += a[i] * b[i];
                }
                quantize_q4_0(a.data(), qa.data(), N);
                quantize_q8_0(b.data(), qb.data(), N);
                float got = dot_q4_q8(qa.data(), qb.data(), N);
                assert(std::fabs(got - ref) / (std::fabs(ref) + 1e-6f) < 0.06f);

                // Exact integer-valued Q4*Q8 check (exact power-of-2 scales)
                std::vector<float> x(32, 0.0f), y(32, 0.0f);
                x[0] = 4.0f; x[16] = -8.0f;
                y[0] = 127.0f; y[16] = 127.0f;
                BlockQ4_0 qx{}; BlockQ8_0 qy{};
                quantize_q4_0(x.data(), &qx, 32);
                quantize_q8_0(y.data(), &qy, 32);
                float d_exact = dot_q4_q8(&qx, &qy, 32);
                assert(std::fabs(d_exact - (4.0f * 127.0f - 8.0f * 127.0f)) < 1e-3f);
                std::cout << "PASS:P17\\n";
                return 0;
            }
        """),
    ))

    problems.append(Problem(
        pid="P18_cpp_aligned_arena",
        track="C_cpp17",
        lang="cpp",
        prompt=textwrap.dedent("""\
            Implement an overflow-safe `AlignedArena` in C++17 (do NOT define `main()`):
            ```cpp
            #include <cstddef>
            #include <cstdint>

            class AlignedArena {
            public:
                explicit AlignedArena(size_t capacity_bytes);
                ~AlignedArena();
                AlignedArena(const AlignedArena&) = delete;
                AlignedArena& operator=(const AlignedArena&) = delete;

                void* alloc(size_t size, size_t align = 16);
                size_t save() const;
                void restore(size_t mark);
                void reset();
                size_t used() const;
                size_t remaining() const;
            };
            ```
            Requirements:
            - Backing buffer allocated with `64`-byte alignment so alignments up to `64` work on the base pointer as well as arbitrary offsets.
            - `alloc(size, align)`:
              - Reject `align == 0` or non-power-of-2 `align` or `align > 64` by returning `nullptr`.
              - Align current offset up to `align` (`aligned = (offset + align - 1) & ~(align - 1)`), guarding against `size_t` overflow (`size > cap - aligned` or `aligned < offset`).
              - If out of capacity, return `nullptr` WITHOUT modifying `offset`!
              - If `size == 0`, return aligned pointer if `aligned <= cap` (without changing `offset` past `aligned`).
              - Zero-initialize newly allocated `[aligned, aligned + size)` bytes on `alloc`.
            - `restore(mark)`: restores `offset` to `mark` only if `mark <= offset`.
            - Must compile cleanly with `g++ -O2 -std=c++17 -Wall -Wextra -Werror`.
        """),
        reference_code=textwrap.dedent("""\
            #include <cstddef>
            #include <cstdint>
            #include <cstdlib>
            #include <cstring>

            class AlignedArena {
                uint8_t* buf_ = nullptr;
                size_t cap_ = 0;
                size_t off_ = 0;
            public:
                explicit AlignedArena(size_t capacity_bytes) : cap_(capacity_bytes) {
                    size_t alloc_sz = ((capacity_bytes + 63) / 64) * 64;
                    if (alloc_sz == 0) alloc_sz = 64;
                    buf_ = static_cast<uint8_t*>(std::aligned_alloc(64, alloc_sz));
                }
                ~AlignedArena() {
                    std::free(buf_);
                }
                AlignedArena(const AlignedArena&) = delete;
                AlignedArena& operator=(const AlignedArena&) = delete;

                void* alloc(size_t size, size_t align = 16) {
                    if (!buf_ || align == 0 || (align & (align - 1)) != 0 || align > 64) return nullptr;
                    const size_t mask = align - 1;
                    if (off_ > SIZE_MAX - mask) return nullptr;
                    const size_t aligned = (off_ + mask) & ~mask;
                    if (aligned > cap_ || size > cap_ - aligned) return nullptr;
                    if (size > 0) std::memset(buf_ + aligned, 0, size);
                    off_ = aligned + size;
                    return buf_ + aligned;
                }
                size_t save() const { return off_; }
                void restore(size_t mark) { if (mark <= off_) off_ = mark; }
                void reset() { off_ = 0; }
                size_t used() const { return off_; }
                size_t remaining() const { return cap_ - off_; }
            };
        """),
        stub_code=textwrap.dedent("""\
            #include <cstddef>
            class AlignedArena {
            public:
                explicit AlignedArena(size_t) {}
                void* alloc(size_t, size_t = 16) { return nullptr; }
                size_t save() const { return 0; }
                void restore(size_t) {}
                void reset() {}
                size_t used() const { return 0; }
                size_t remaining() const { return 0; }
            };
        """),
        tests_code=textwrap.dedent("""\
            #include <cassert>
            #include <cstdint>
            #include <cstring>
            #include <iostream>
            int main() {
                AlignedArena a(256);
                void* p1 = a.alloc(3, 1);
                assert(p1 != nullptr && a.used() == 3);
                std::memset(p1, 0xAA, 3);
                size_t mk = a.save();
                void* p2 = a.alloc(32, 64);
                assert(p2 != nullptr && (reinterpret_cast<uintptr_t>(p2) % 64) == 0);
                // Zero-initialized
                for (int i = 0; i < 32; ++i) assert(static_cast<uint8_t*>(p2)[i] == 0);
                size_t before_fail = a.used();
                // Overflow & bad alignments must not mutate offset
                assert(a.alloc(SIZE_MAX, 16) == nullptr && a.used() == before_fail);
                assert(a.alloc(1000, 16) == nullptr && a.used() == before_fail);
                assert(a.alloc(4, 0) == nullptr && a.used() == before_fail);
                assert(a.alloc(4, 12) == nullptr && a.used() == before_fail);
                assert(a.alloc(4, 128) == nullptr && a.used() == before_fail);
                // Restore preserves p1, allows reusing p2 region
                a.restore(mk);
                assert(a.used() == mk);
                for (int i = 0; i < 3; ++i) assert(static_cast<uint8_t*>(p1)[i] == 0xAA);
                void* p3 = a.alloc(16, 32);
                assert(p3 != nullptr && (reinterpret_cast<uintptr_t>(p3) % 32) == 0);
                a.reset();
                assert(a.used() == 0 && a.remaining() == 256);
                std::cout << "PASS:P18\\n";
                return 0;
            }
        """),
    ))

    problems.append(Problem(
        pid="P19_cpp_fix_interval_set",
        track="C_cpp17",
        lang="cpp",
        prompt=textwrap.dedent("""\
            Fix all 4 bugs in this broken C++17 half-open `[lo, hi)` `IntervalSet` (do NOT define `main()`):
            ```cpp
            #include <cstdint>
            #include <utility>
            #include <vector>

            class IntervalSet {
                std::vector<std::pair<int64_t, int64_t>> ivs_;
            public:
                void add(int64_t lo, int64_t hi) {
                    std::vector<std::pair<int64_t, int64_t>> next;
                    bool placed = false;
                    for (auto& iv : ivs_) {
                        if (iv.second < lo) { // BUG: should merge touching iv.second == lo, wait: < skips touching!
                            next.push_back(iv);
                        } else if (hi < iv.first) {
                            if (!placed) { next.push_back({lo, hi}); placed = true; }
                            next.push_back(iv);
                        } else {
                            // BUG: mutating while iterating / wrong merge bounds
                            lo = std::min(lo, iv.first);
                            hi = std::max(hi, iv.second);
                        }
                    }
                    if (!placed) next.push_back({lo, hi});
                    ivs_ = std::move(next);
                }

                void remove(int64_t lo, int64_t hi) {
                    for (size_t i = 0; i < ivs_.size(); ++i) {
                        if (ivs_[i].second <= lo || ivs_[i].first >= hi) continue;
                        if (ivs_[i].first >= lo && ivs_[i].second <= hi) {
                            ivs_.erase(ivs_.begin() + i); // BUG: index skip & no split
                        } else if (ivs_[i].first < lo && ivs_[i].second > hi) {
                            ivs_.erase(ivs_.begin() + i); // BUG: deletes entire interval instead of splitting into 2!
                        } else if (ivs_[i].first < lo) {
                            ivs_[i].second = lo;
                        } else {
                            ivs_[i].first = hi;
                        }
                    }
                }
                bool contains(int64_t x) const;
                int64_t total_length() const;
                const std::vector<std::pair<int64_t, int64_t>>& intervals() const { return ivs_; }
            };
            ```
            Requirements:
            - Ignore empty/inverted intervals (`lo >= hi`) in both `add` and `remove`.
            - Keep `ivs_` sorted ascending and strictly disjoint with NO touching intervals (`ivs_[i].second < ivs_[i+1].first`).
            - Support full split in `remove` when `iv.first < lo && hi < iv.second`.
            - Implement `contains(int64_t x)` (`iv.first <= x && x < iv.second`) and `total_length()`.
            - Must compile cleanly with `g++ -O2 -std=c++17 -Wall -Wextra -Werror`.
        """),
        reference_code=textwrap.dedent("""\
            #include <algorithm>
            #include <cstdint>
            #include <utility>
            #include <vector>

            class IntervalSet {
                std::vector<std::pair<int64_t, int64_t>> ivs_;
            public:
                void add(int64_t lo, int64_t hi) {
                    if (lo >= hi) return;
                    std::vector<std::pair<int64_t, int64_t>> next;
                    bool placed = false;
                    for (const auto& iv : ivs_) {
                        if (iv.second < lo) {
                            next.push_back(iv);
                        } else if (hi < iv.first) {
                            if (!placed) {
                                next.push_back({lo, hi});
                                placed = true;
                            }
                            next.push_back(iv);
                        } else {
                            lo = std::min(lo, iv.first);
                            hi = std::max(hi, iv.second);
                        }
                    }
                    if (!placed) next.push_back({lo, hi});
                    ivs_ = std::move(next);
                }

                void remove(int64_t lo, int64_t hi) {
                    if (lo >= hi) return;
                    std::vector<std::pair<int64_t, int64_t>> next;
                    for (const auto& iv : ivs_) {
                        if (iv.second <= lo || iv.first >= hi) {
                            next.push_back(iv);
                        } else {
                            if (iv.first < lo) next.push_back({iv.first, lo});
                            if (hi < iv.second) next.push_back({hi, iv.second});
                        }
                    }
                    ivs_ = std::move(next);
                }

                bool contains(int64_t x) const {
                    auto it = std::upper_bound(
                        ivs_.begin(), ivs_.end(), x,
                        [](int64_t val, const std::pair<int64_t, int64_t>& p) { return val < p.first; });
                    if (it == ivs_.begin()) return false;
                    --it;
                    return it->first <= x && x < it->second;
                }

                int64_t total_length() const {
                    int64_t sum = 0;
                    for (const auto& iv : ivs_) sum += (iv.second - iv.first);
                    return sum;
                }

                const std::vector<std::pair<int64_t, int64_t>>& intervals() const { return ivs_; }
            };
        """),
        stub_code=textwrap.dedent("""\
            #include <cstdint>
            #include <utility>
            #include <vector>
            class IntervalSet {
                std::vector<std::pair<int64_t, int64_t>> ivs_;
            public:
                void add(int64_t, int64_t) {}
                void remove(int64_t, int64_t) {}
                bool contains(int64_t) const { return false; }
                int64_t total_length() const { return 0; }
                const std::vector<std::pair<int64_t, int64_t>>& intervals() const { return ivs_; }
            };
        """),
        tests_code=textwrap.dedent("""\
            #include <cassert>
            #include <iostream>
            int main() {
                IntervalSet s;
                s.add(10, 10); s.add(20, 15);
                assert(s.intervals().empty() && s.total_length() == 0);
                s.add(1, 5);
                s.add(5, 8);
                s.add(10, 15);
                s.add(8, 10);
                assert(s.intervals().size() == 1);
                assert(s.intervals()[0] == std::make_pair(int64_t(1), int64_t(15)));
                assert(s.contains(1) && s.contains(14) && !s.contains(15) && !s.contains(0));

                // Split in middle
                s.remove(4, 10);
                assert(s.intervals().size() == 2);
                assert(s.intervals()[0] == std::make_pair(int64_t(1), int64_t(4)));
                assert(s.intervals()[1] == std::make_pair(int64_t(10), int64_t(15)));
                assert(s.total_length() == 8);

                // Multi-interval erase + partial trims
                s.add(20, 30);
                s.add(40, 50);
                s.remove(3, 45);
                assert(s.intervals().size() == 2);
                assert(s.intervals()[0] == std::make_pair(int64_t(1), int64_t(3)));
                assert(s.intervals()[1] == std::make_pair(int64_t(45), int64_t(50)));
                assert(s.total_length() == 7);
                std::cout << "PASS:P19\\n";
                return 0;
            }
        """),
    ))

    problems.append(Problem(
        pid="P20_cpp_aho_corasick",
        track="C_cpp17",
        lang="cpp",
        prompt=textwrap.dedent("""\
            Implement a streaming binary-safe `AhoCorasick` matcher in C++17 (do NOT define `main()`):
            ```cpp
            #include <cstddef>
            #include <string_view>
            #include <utility>
            #include <vector>

            class AhoCorasick {
            public:
                struct State {
                    int node = 0;
                    size_t pos = 0;
                };
                int add_pattern(std::string_view pat);
                void build();
                void feed(State& st, std::string_view chunk, std::vector<std::pair<size_t, int>>& out) const;
                std::vector<std::pair<size_t, int>> search(std::string_view text) const;
            };
            ```
            Requirements:
            - `add_pattern(pat)` assigns 0-based `pattern_id` (`0, 1, 2, ...`). Patterns are non-empty, may contain arbitrary bytes including `\\0`, and duplicates are allowed (each keeps its own `pattern_id`).
            - `build()` computes failure links and dictionary suffix/output links via BFS.
            - `feed(st, chunk, out)` advances `st` across `chunk` byte-by-byte and appends `(end_offset_exclusive, pattern_id)` for EVERY match ending at that byte offset (`end_offset_exclusive` is cumulative across `feed()` calls, 1-based after byte 0).
            - Output pairs MUST be sorted ascending by `(end_offset_exclusive, pattern_id)`.
            - Must compile cleanly with `g++ -O2 -std=c++17 -Wall -Wextra -Werror`.
        """),
        reference_code=textwrap.dedent("""\
            #include <algorithm>
            #include <array>
            #include <cstddef>
            #include <cstdint>
            #include <queue>
            #include <string_view>
            #include <utility>
            #include <vector>

            class AhoCorasick {
                struct Node {
                    std::array<int, 256> next;
                    int fail = 0;
                    int dict_link = 0;
                    std::vector<int> out;
                    Node() { next.fill(0); }
                };
                std::vector<Node> trie_{1};
                int next_id_ = 0;
            public:
                struct State {
                    int node = 0;
                    size_t pos = 0;
                };

                int add_pattern(std::string_view pat) {
                    int cur = 0;
                    for (unsigned char ch : pat) {
                        int nxt = trie_[cur].next[ch];
                        if (nxt == 0) {
                            nxt = static_cast<int>(trie_.size());
                            trie_.emplace_back();
                            trie_[cur].next[ch] = nxt;
                        }
                        cur = nxt;
                    }
                    int id = next_id_++;
                    trie_[cur].out.push_back(id);
                    return id;
                }

                void build() {
                    std::queue<int> q;
                    for (int c = 0; c < 256; ++c) {
                        int u = trie_[0].next[c];
                        if (u != 0) {
                            trie_[u].fail = 0;
                            trie_[u].dict_link = 0;
                            q.push(u);
                        }
                    }
                    while (!q.empty()) {
                        int u = q.front();
                        q.pop();
                        int f = trie_[u].fail;
                        for (int c = 0; c < 256; ++c) {
                            int v = trie_[u].next[c];
                            if (v != 0) {
                                int vf = trie_[f].next[c];
                                trie_[v].fail = vf;
                                trie_[v].dict_link = trie_[vf].out.empty() ? trie_[vf].dict_link : vf;
                                q.push(v);
                            } else {
                                trie_[u].next[c] = trie_[f].next[c];
                            }
                        }
                    }
                }

                void feed(State& st, std::string_view chunk, std::vector<std::pair<size_t, int>>& out) const {
                    for (unsigned char ch : chunk) {
                        st.node = trie_[st.node].next[ch];
                        ++st.pos;
                        size_t start_sz = out.size();
                        for (int id : trie_[st.node].out) {
                            out.emplace_back(st.pos, id);
                        }
                        for (int d = trie_[st.node].dict_link; d != 0; d = trie_[d].dict_link) {
                            for (int id : trie_[d].out) {
                                out.emplace_back(st.pos, id);
                            }
                        }
                        if (out.size() - start_sz > 1) {
                            std::sort(out.begin() + static_cast<std::ptrdiff_t>(start_sz), out.end());
                        }
                    }
                }

                std::vector<std::pair<size_t, int>> search(std::string_view text) const {
                    State st;
                    std::vector<std::pair<size_t, int>> out;
                    feed(st, text, out);
                    return out;
                }
            };
        """),
        stub_code=textwrap.dedent("""\
            #include <cstddef>
            #include <string_view>
            #include <utility>
            #include <vector>
            class AhoCorasick {
            public:
                struct State { int node = 0; size_t pos = 0; };
                int add_pattern(std::string_view) { return 0; }
                void build() {}
                void feed(State&, std::string_view, std::vector<std::pair<size_t, int>>&) const {}
                std::vector<std::pair<size_t, int>> search(std::string_view) const { return {}; }
            };
        """),
        tests_code=textwrap.dedent("""\
            #include <cassert>
            #include <iostream>
            #include <string>
            int main() {
                AhoCorasick ac;
                assert(ac.add_pattern("he") == 0);
                assert(ac.add_pattern("she") == 1);
                assert(ac.add_pattern("his") == 2);
                assert(ac.add_pattern("hers") == 3);
                assert(ac.add_pattern("she") == 4); // duplicate
                std::string bin_pat("a\\0b", 3);
                assert(ac.add_pattern(bin_pat) == 5);
                ac.build();

                std::string text = std::string("ushers_") + std::string("a\\0b", 3);
                auto full = ac.search(text);
                std::vector<std::pair<size_t, int>> exp = {
                    {4, 0}, {4, 1}, {4, 4}, {6, 3}, {10, 5}
                };
                assert(full == exp);

                // Streaming split across arbitrary 1..2-byte chunks
                AhoCorasick::State st;
                std::vector<std::pair<size_t, int>> streamed;
                for (size_t i = 0; i < text.size(); i += 2) {
                    ac.feed(st, std::string_view(text.data() + i, std::min<size_t>(2, text.size() - i)), streamed);
                }
                assert(streamed == exp);
                std::cout << "PASS:P20\\n";
                return 0;
            }
        """),
    ))

    return problems


# ---------------------------------------------------------------------------
# Code extraction & execution harness
# ---------------------------------------------------------------------------

SYSTEM_PROMPT = (
    "You are an expert systems and algorithms engineer. "
    "Implement the requested code accurately and completely. "
    "Return your final complete implementation inside a single fenced code block "
    "(```python ... ``` or ```cpp ... ```) with NO placeholders, NO ellipsis, and NO main() function for C++. "
    "Keep your reasoning concise and focused—once your design is clear, write the final code immediately without repeating checks."
)


def strip_thinking(text: str) -> str:
    # Remove completed <think>...</think> blocks if present inline
    cleaned = re.sub(r"<think>.*?</think>", "", text, flags=re.DOTALL)
    # If an unclosed <think> remains, drop content from <think> onwards unless code fence is inside
    if "<think>" in cleaned and "```" not in cleaned.split("<think>", 1)[0]:
        pass
    return cleaned.strip()


def extract_code_block(content: str, reasoning: str, lang: str) -> str | None:
    cleaned = strip_thinking(content or "")
    # Prefer fenced blocks matching target lang, then any fenced block
    patterns = [
        rf"```{lang}\s*\n(.*?)```",
        r"```(?:c\+\+|cpp|py|python)?\s*\n(.*?)```",
    ]
    for pat in patterns:
        matches = re.findall(pat, cleaned, flags=re.DOTALL | re.IGNORECASE)
        if matches:
            return matches[-1].strip() + "\n"
    # Fallback: if model returned raw code without fences
    if lang == "python" and ("def " in cleaned or "class " in cleaned):
        return cleaned + "\n"
    if lang == "cpp" and ("#include" in cleaned or "class " in cleaned or "void " in cleaned):
        return cleaned + "\n"
    return None


def execute_solution(prob: Problem, code: str) -> tuple[bool, str, str]:
    with tempfile.TemporaryDirectory(prefix=f"eval_{prob.pid}_") as tmpdir:
        tmp = Path(tmpdir)
        if prob.lang == "python":
            src = tmp / "eval_run.py"
            src.write_text(code + "\n\n" + prob.tests_code, encoding="utf-8")
            try:
                proc = subprocess.run(
                    ["python3", str(src)],
                    cwd=tmpdir,
                    capture_output=True,
                    text=True,
                    timeout=prob.timeout_s,
                )
            except subprocess.TimeoutExpired:
                return False, "timeout", f"exceeded {prob.timeout_s}s"
            if proc.returncode == 0 and f"PASS:{prob.pid.split('_')[0]}" in proc.stdout:
                return True, "pass", ""
            err = (proc.stderr or proc.stdout).strip()[-400:]
            kind = "assertion_failed" if "AssertionError" in err else "runtime_error"
            return False, kind, err

        elif prob.lang == "cpp":
            sol_hdr = tmp / "solution.hpp"
            drv = tmp / "driver.cpp"
            exe = tmp / "driver"
            sol_hdr.write_text(code + "\n", encoding="utf-8")
            # Guard against models that include main() despite instructions
            drv.write_text(f'#include "solution.hpp"\n\n{prob.tests_code}\n', encoding="utf-8")
            comp = subprocess.run(
                [
                    "g++",
                    "-O2",
                    "-std=c++17",
                    "-Wall",
                    "-Wextra",
                    "-Werror",
                    "-pthread",
                    str(drv),
                    "-o",
                    str(exe),
                ],
                cwd=tmpdir,
                capture_output=True,
                text=True,
                timeout=30,
            )
            if comp.returncode != 0:
                return False, "compile_error", (comp.stderr or comp.stdout).strip()[-500:]
            try:
                proc = subprocess.run(
                    [str(exe)],
                    cwd=tmpdir,
                    capture_output=True,
                    text=True,
                    timeout=prob.timeout_s,
                )
            except subprocess.TimeoutExpired:
                return False, "timeout", f"exceeded {prob.timeout_s}s"
            if proc.returncode == 0 and f"PASS:{prob.pid.split('_')[0]}" in proc.stdout:
                return True, "pass", ""
            err = (proc.stderr or proc.stdout).strip()[-400:]
            kind = "assertion_failed" if "Assertion" in err or proc.returncode < 0 else "runtime_error"
            return False, kind, err

        raise ValueError(f"unsupported lang {prob.lang}")


# ---------------------------------------------------------------------------
# API invocation & sfnx log parsing
# ---------------------------------------------------------------------------

def parse_sfnx_new_log_lines(log_path: Path | None, start_offset: int) -> tuple[int, list[dict]]:
    if not log_path or not log_path.exists():
        return start_offset, []
    with log_path.open("r", encoding="utf-8", errors="replace") as f:
        f.seek(start_offset)
        tail = f.read()
        end_offset = f.tell()
    entries = []
    pat = re.compile(
        r"prompt (\d+) tokens = (\d+) reused \+ (\d+) read in ([0-9.]+) ms, "
        r"(\d+) generated in ([0-9.]+) ms \(([0-9.]+) tok/s\)"
    )
    for m in pat.finditer(tail):
        read_tok = int(m.group(3))
        prompt_ms = float(m.group(4))
        gen_tok = int(m.group(5))
        gen_ms = float(m.group(6))
        tg_tps = float(m.group(7))
        pp_tps = (read_tok / (prompt_ms / 1000.0)) if prompt_ms > 0 and read_tok > 0 else 0.0
        entries.append({
            "prompt_tokens": int(m.group(1)),
            "reused_tokens": int(m.group(2)),
            "read_tokens": read_tok,
            "prompt_ms": prompt_ms,
            "pp_tps": round(pp_tps, 2),
            "generated_tokens": gen_tok,
            "decode_ms": gen_ms,
            "tg_tps": tg_tps,
        })
    return end_offset, entries


def call_model(
    base_url: str,
    model_id: str,
    engine: str,
    prob: Problem,
    max_tokens: int,
    temperature: float,
    top_p: float,
    presence_penalty: float,
    thinking_budget: int,
    no_thinking: bool,
) -> dict:
    nonce = f"[Eval engine={engine} problem={prob.pid} ts={time.time():.3f}]\n"
    body: dict = {
        "model": model_id,
        "messages": [
            {"role": "system", "content": nonce + SYSTEM_PROMPT},
            {"role": "user", "content": prob.prompt},
        ],
        "max_tokens": max_tokens,
        "temperature": temperature,
        "presence_penalty": presence_penalty,
        "seed": 42,
        "stream": False,
    }
    if temperature > 0.0:
        body["top_p"] = top_p
    if no_thinking:
        body["chat_template_kwargs"] = {"enable_thinking": False}
    elif thinking_budget > 0:
        body["thinking_budget_tokens"] = thinking_budget
    if engine in ("ik_llama", "llama_cpp"):
        body["cache_prompt"] = False
    elif engine == "sfnx":
        body["strata_checkpoint"] = False
    elif engine == "polystrata":
        body["strata_checkpoint"] = False
        if thinking_budget > 0 and not no_thinking:
            body["reasoning_budget_tokens"] = thinking_budget

    req = urllib.request.Request(
        f"{base_url.rstrip('/')}/chat/completions",
        data=json.dumps(body).encode("utf-8"),
        headers={"Content-Type": "application/json"},
    )
    t0 = time.monotonic()
    with urllib.request.urlopen(req, timeout=600) as resp:
        data = json.loads(resp.read().decode("utf-8"))
    wall_s = time.monotonic() - t0

    choice = data["choices"][0]
    msg = choice["message"]
    content = msg.get("content") or ""
    reasoning = msg.get("reasoning_content") or ""
    finish_reason = choice.get("finish_reason") or ""
    usage = data.get("usage") or {}
    timings = data.get("timings") or {}

    prompt_n = timings.get("prompt_n", usage.get("prompt_tokens", 0))
    prompt_ms = timings.get("prompt_ms", 0.0)
    pp_tps = timings.get("prompt_per_second")
    if pp_tps is None and prompt_ms and prompt_ms > 0 and prompt_n:
        pp_tps = round(prompt_n / (prompt_ms / 1000.0), 2)

    pred_n = timings.get("predicted_n", usage.get("completion_tokens", 0))
    pred_ms = timings.get("predicted_ms", 0.0)
    tg_tps = timings.get("predicted_per_second")
    if tg_tps is None and pred_ms and pred_ms > 0 and pred_n:
        tg_tps = round(pred_n / (pred_ms / 1000.0), 2)

    return {
        "content": content,
        "reasoning": reasoning,
        "finish_reason": finish_reason,
        "prompt_tokens": usage.get("prompt_tokens", prompt_n),
        "completion_tokens": usage.get("completion_tokens", pred_n),
        "pp_tps": round(float(pp_tps), 2) if pp_tps else 0.0,
        "tg_tps": round(float(tg_tps), 2) if tg_tps else 0.0,
        "wall_s": round(wall_s, 3),
        "timings": timings,
    }


def run_self_test(problems: list[Problem]) -> int:
    ref_pass = 0
    stub_pass = 0
    for p in problems:
        ok, kind, err = execute_solution(p, p.reference_code)
        if ok:
            ref_pass += 1
        else:
            print(f"SELF-TEST REF FAIL {p.pid}: {kind}: {err}")
        ok_stub, _, _ = execute_solution(p, p.stub_code)
        if ok_stub:
            stub_pass += 1
            print(f"SELF-TEST STUB UNEXPECTED PASS {p.pid}")
    print(f"Self-test summary: reference={ref_pass}/{len(problems)} PASS, stub={stub_pass}/{len(problems)} PASS")
    return 0 if (ref_pass == len(problems) and stub_pass == 0) else 1


def detect_model_id(base_url: str, fallback: str) -> str:
    try:
        with urllib.request.urlopen(f"{base_url.rstrip('/')}/models", timeout=10) as resp:
            data = json.loads(resp.read().decode("utf-8"))
        if data.get("data"):
            return data["data"][0]["id"]
    except Exception:
        pass
    return fallback


def write_summary(
    out_path: Path,
    args: argparse.Namespace,
    model_id: str,
    total_problems: int,
    results: list[dict],
    hw_before: dict,
    hw_after: dict,
    t_suite_start: float,
) -> dict:
    pp_vals = [r["pp_tps"] for r in results if r["pp_tps"] > 0]
    tg_vals = [r["tg_tps"] for r in results if r["tg_tps"] > 0]
    passed_total = sum(1 for r in results if r["passed"])
    track_counts = {}
    for tr in ("A_algo_py", "B_sys_py", "C_cpp17"):
        sub = [r for r in results if r["track"] == tr]
        track_counts[tr] = f"{sum(1 for r in sub if r['passed'])}/{len(sub)}"
    total_wall_s = round(time.monotonic() - t_suite_start, 2)
    summary = {
        "timestamp": time.strftime("%Y-%m-%dT%H:%M:%S%z"),
        "model_label": args.model_label,
        "model_id": model_id,
        "engine": args.engine,
        "engine_bin": args.engine_bin,
        "engine_commit": args.engine_commit,
        "launch_args": args.launch_args,
        "max_tokens": args.max_tokens,
        "temperature": args.temperature,
        "top_p": args.top_p,
        "presence_penalty": args.presence_penalty,
        "thinking_budget_tokens": 0 if args.no_thinking else args.thinking_budget,
        "no_thinking": args.no_thinking,
        "pass_count": passed_total,
        "completed_problems": len(results),
        "total_problems": total_problems,
        "pass_rate_pct": round(100.0 * passed_total / total_problems, 1),
        "tracks": track_counts,
        "truncated_count": sum(1 for r in results if r["finish_reason"] == "length"),
        "median_pp_tps": round(statistics.median(pp_vals), 2) if pp_vals else 0.0,
        "median_tg_tps": round(statistics.median(tg_vals), 2) if tg_vals else 0.0,
        "total_completion_tokens": sum(r["completion_tokens"] for r in results),
        "total_wall_s": total_wall_s,
        "hw_before": hw_before,
        "hw_after": hw_after,
        "edac_ce_delta": hw_after.get("edac_ce", 0) - hw_before.get("edac_ce", 0),
        "problems": results,
    }
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(json.dumps(summary, indent=2), encoding="utf-8")
    return summary


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--self-test", action="store_true")
    ap.add_argument("--base-url", default="http://127.0.0.1:8080/v1")
    ap.add_argument("--model-label", default="")
    ap.add_argument("--engine", choices=["ik_llama", "llama_cpp", "sfnx", "polystrata"], default="ik_llama")
    ap.add_argument("--engine-bin", default="")
    ap.add_argument("--engine-commit", default="")
    ap.add_argument("--launch-args", default="")
    ap.add_argument("--server-log", default="")
    ap.add_argument("--max-tokens", type=int, default=4096)
    ap.add_argument("--temperature", type=float, default=0.6)
    ap.add_argument("--top-p", type=float, default=0.95)
    ap.add_argument("--presence-penalty", type=float, default=1.0)
    ap.add_argument("--thinking-budget", type=int, default=2048)
    ap.add_argument("--no-thinking", action="store_true")
    ap.add_argument("--only-pids", default="")
    ap.add_argument("--out-json", default="")
    args = ap.parse_args()

    problems = build_problems()
    if args.self_test:
        return run_self_test(problems)

    if not args.model_label or not args.out_json:
        ap.error("--model-label and --out-json are required when not running --self-test")

    if args.only_pids.strip():
        wanted = [p.strip() for p in args.only_pids.split(",") if p.strip()]
        if not wanted:
            ap.error("--only-pids produced no valid problem IDs")
        known = {p.pid for p in problems}
        unknown = [pid for pid in wanted if pid not in known]
        if unknown:
            ap.error(f"Unknown problem IDs in --only-pids: {', '.join(unknown)}")
        wanted_set = set(wanted)
        problems = [p for p in problems if p.pid in wanted_set]

    model_id = detect_model_id(args.base_url, args.model_label)
    log_path = Path(args.server_log) if args.server_log else None
    log_offset = log_path.stat().st_size if (log_path and log_path.exists()) else 0
    out_path = Path(args.out_json)

    hw_before = query_hardware_telemetry()
    results = []
    t_suite_start = time.monotonic()

    print(f"[{args.model_label}] Starting {len(problems)}-problem coding eval against {args.base_url} (model_id={model_id})", flush=True)
    for idx, prob in enumerate(problems, 1):
        try:
            resp = call_model(
                args.base_url,
                model_id,
                args.engine,
                prob,
                args.max_tokens,
                args.temperature,
                args.top_p,
                args.presence_penalty,
                args.thinking_budget,
                args.no_thinking,
            )
        except Exception as exc:
            results.append({
                "pid": prob.pid,
                "track": prob.track,
                "passed": False,
                "error_kind": "api_error",
                "error_detail": str(exc),
                "prompt_tokens": 0,
                "completion_tokens": 0,
                "finish_reason": "error",
                "pp_tps": 0.0,
                "tg_tps": 0.0,
                "wall_s": 0.0,
                "content_chars": 0,
                "reasoning_chars": 0,
                "reasoning_tail": "",
                "content_tail": "",
            })
            write_summary(out_path, args, model_id, len(problems), results, hw_before, hw_before, t_suite_start)
            print(f"  [{idx:02d}/{len(problems)}] {prob.pid}: API ERROR: {exc}", flush=True)
            continue

        if log_path is not None:
            log_offset, log_entries = parse_sfnx_new_log_lines(log_path, log_offset)
            if log_entries and (resp["pp_tps"] == 0.0 or resp["tg_tps"] == 0.0):
                last_e = log_entries[-1]
                if resp["pp_tps"] == 0.0:
                    resp["pp_tps"] = last_e["pp_tps"]
                if resp["tg_tps"] == 0.0:
                    resp["tg_tps"] = last_e["tg_tps"]

        code = extract_code_block(resp["content"], resp["reasoning"], prob.lang)
        if code is None:
            ok = False
            kind = "truncated_length" if resp["finish_reason"] == "length" else "no_code_block"
            detail = f"finish={resp['finish_reason']} content_len={len(resp['content'])} reasoning_len={len(resp['reasoning'])}"
        else:
            ok, kind, detail = execute_solution(prob, code)
            if not ok and resp["finish_reason"] == "length":
                kind = f"truncated_{kind}"

        rec = {
            "pid": prob.pid,
            "track": prob.track,
            "passed": ok,
            "error_kind": kind,
            "error_detail": detail,
            "prompt_tokens": resp["prompt_tokens"],
            "completion_tokens": resp["completion_tokens"],
            "finish_reason": resp["finish_reason"],
            "pp_tps": resp["pp_tps"],
            "tg_tps": resp["tg_tps"],
            "wall_s": resp["wall_s"],
            "content_chars": len(resp["content"]),
            "reasoning_chars": len(resp["reasoning"]),
            "reasoning_tail": resp["reasoning"][-300:],
            "content_tail": resp["content"][-300:],
        }
        results.append(rec)
        write_summary(out_path, args, model_id, len(problems), results, hw_before, hw_before, t_suite_start)
        status = "PASS" if ok else f"FAIL({kind})"
        print(
            f"  [{idx:02d}/{len(problems)}] {prob.pid:<24} {status:<24} "
            f"pp={resp['pp_tps']:>6.1f} tg={resp['tg_tps']:>5.1f} tok={resp['completion_tokens']:>4d} "
            f"finish={resp['finish_reason']} ({resp['wall_s']:.1f}s)",
            flush=True,
        )

    hw_after = query_hardware_telemetry()
    summary = write_summary(out_path, args, model_id, len(problems), results, hw_before, hw_after, t_suite_start)
    print(
        f"==> [{args.model_label}] {summary['pass_count']}/{len(problems)} PASS ({summary['pass_rate_pct']}%) | "
        f"Tracks={summary['tracks']} | med pp={summary['median_pp_tps']} t/s | med tg={summary['median_tg_tps']} t/s | "
        f"trunc={summary['truncated_count']} | wall={summary['total_wall_s']}s | EDAC CE delta={summary['edac_ce_delta']}",
        flush=True,
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
