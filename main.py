"""Exact 0/1 knapsack solver for make.fun's "0/1 Knapsack Blitz" bounty.

Reads one batch from /input/<id>.in, writes one answer per case to
/output/<id>.out.  Standard input is closed and standard output is not read
by the harness, so all I/O is through those files (a stdin/stdout fallback
is kept only for local testing).

Every case is solved exactly.  Per case the solver picks the cheapest exact
method for the case's shape (n = usable items, W = capacity,
V = usable items' total value):

  * all items fit            -> answer is the total value (a single pass);
  * weight DP                -> O(n * W) cells, one list-comprehension pass
                                per item, the fastest pure-Python inner loop
                                we measured;
  * value DP                 -> O(n * V) cells, min-weight for each value;
  * meet in the middle       -> O(2**(n/2)) subsets for n <= 34, with both
                                halves Pareto-filtered and the right half
                                searched with bisect.

The choice uses measured per-cell costs (weight-DP cell ~55 ns, value-DP
cell ~100 ns, MITM subset ~760 ns on this machine), so the method picked
is the cheapest for the case at hand.  The kit guarantees every case meets
at least one of: n*W <= 2,000,000, n*V <= 2,000,000, n <= 30, or every
usable item fits, so the chosen method is always affordable.

Python 3.13, standard library only, no network, deterministic.
"""

import os
from bisect import bisect_right

# Cost model, in weight-DP-cell equivalents (measured locally):
#   weight-DP cell ~= 55 ns, value-DP cell ~= 100 ns (~2x), MITM subset
#   ~= 760 ns (~13x).
_VALUE_CELL_COST = 2
_MITM_SUBSET_COST = 13
_MITM_MAX_N = 34


def _weight_dp(items, W):
    """0/1 knapsack by capacity.  dp[c] = best value with weight <= c.

    One slice-comprehension per item: the right-hand side is built from
    snapshots of dp, so each item is used at most once.  The conditional
    expression measured ~2.7x faster than max(a, b + v) here.
    """
    dp = [0] * (W + 1)
    for w, v in items:
        dp[w:] = [a if a >= b + v else b + v for a, b in zip(dp[w:], dp)]
    return dp[W]


def _value_dp(items, V, W):
    """0/1 knapsack by value.  dp[x] = min weight achieving value x.

    Any weight above W is "infinity" (W + 1): a state heavier than the
    capacity can never grow into a feasible solution.  The answer is the
    largest value whose min weight fits.
    """
    inf = W + 1
    dp = [inf] * (V + 1)
    dp[0] = 0
    for w, v in items:
        dp[v:] = [a if a <= b + w else b + w for a, b in zip(dp[v:], dp[:-v])]
    for val in range(V, -1, -1):
        if dp[val] <= W:
            return val
    return 0


def _subsets(part, W):
    """All (weight, value) pairs of subsets of part that fit in W."""
    sums = [(0, 0)]
    for w, v in part:
        sums += [(sw + w, sv + v) for sw, sv in sums if sw + w <= W]
    return sums


def _meet_in_middle(items, W):
    """Exact meet in the middle for small n."""
    half = len(items) // 2
    left = _subsets(items[:half], W)
    right = _subsets(items[half:], W)
    right.sort()
    # Pareto filter: keep only subsets whose value beats every lighter one.
    rw = []
    rv = []
    best = -1
    for w, v in right:
        if v > best:
            best = v
            rw.append(w)
            rv.append(v)
    # Same filter on the left half: a left subset that is heavier than
    # another left subset with at least as much value can never improve
    # the answer for any right subset, so it skips the bisect entirely.
    left.sort()
    lw = []
    lv = []
    best = -1
    for w, v in left:
        if v > best:
            best = v
            lw.append(w)
            lv.append(v)
    ans = 0
    for w, v in zip(lw, lv):
        i = bisect_right(rw, W - w) - 1
        if i >= 0:
            tot = v + rv[i]
            if tot > ans:
                ans = tot
    return ans


def _solve_case(items, W, total_value):
    """items: usable (weight <= W, value > 0) items; total weight > W."""
    n = len(items)
    cost_w = n * (W + 1)
    cost_v = n * (total_value + 1) * _VALUE_CELL_COST
    if n <= _MITM_MAX_N:
        half = n // 2
        cost_m = ((1 << half) + (1 << (n - half))) * _MITM_SUBSET_COST
    else:
        cost_m = 1 << 62
    if cost_w <= cost_v and cost_w <= cost_m:
        return _weight_dp(items, W)
    if cost_v <= cost_m:
        return _value_dp(items, total_value, W)
    return _meet_in_middle(items, W)


def solve(data):
    """Solve one whole batch (bytes) -> list of answers, one per case."""
    nums = list(map(int, data.split()))
    if not nums:
        return []
    t = nums[0]
    p = 1
    answers = []
    append = answers.append
    total = len(nums)
    for _ in range(t):
        if p + 1 >= total:
            break
        n = nums[p]
        W = nums[p + 1]
        p += 2
        if n == 0 or W == 0:
            p += 2 * n
            append(0)
            continue
        items = []
        total_weight = 0
        total_value = 0
        end = p + 2 * n
        while p < end:
            w = nums[p]
            v = nums[p + 1]
            p += 2
            if w <= W and v:
                items.append((w, v))
                total_weight += w
                total_value += v
        if not items:
            append(0)
        elif total_weight <= W:
            # Every usable item fits: take them all.
            append(total_value)
        else:
            append(_solve_case(items, W, total_value))
    return answers


def main():
    in_dir = os.environ.get("MAKEFUN_INPUT_DIR", "/input")
    out_dir = os.environ.get("MAKEFUN_OUTPUT_DIR", "/output")
    try:
        names = os.listdir(in_dir)
    except OSError:
        names = []
    if names:
        in_name = None
        for nm in names:
            if nm.endswith(".in"):
                in_name = nm
                break
        if in_name is None:
            in_name = names[0]
        with open(os.path.join(in_dir, in_name), "rb") as f:
            data = f.read()
        stem = in_name[:-3] if in_name.endswith(".in") else in_name
        out_path = os.path.join(out_dir, stem + ".out")
    else:
        import sys
        data = sys.stdin.buffer.read()
        out_path = None
    answers = solve(data)
    text = "\n".join(map(str, answers))
    if text:
        text += "\n"
    if out_path is not None:
        os.makedirs(out_dir, exist_ok=True)
        with open(out_path, "w", encoding="ascii") as f:
            f.write(text)
    else:
        import sys
        sys.stdout.write(text)


if __name__ == "__main__":
    main()
