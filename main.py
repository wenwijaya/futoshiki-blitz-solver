#!/usr/bin/env python3
"""Futoshiki Blitz solver.

Reads a batch of Futoshiki puzzles and writes the unique solution of
each one.  In grading the batch is the single file in /input (or
$MAKEFUN_INPUT_DIR) and the answer goes to the matching file in
/output (or $MAKEFUN_OUTPUT_DIR); run by hand with no input file it
reads standard input and writes standard output.

Method: every cell keeps a bitmask of its still-possible values.
A work queue propagates three deductions to a fixed point:

* a cell with one value left removes that value from its row and
  column peers;
* for an inequality a < b, a keeps only values below b's largest
  possible value and b keeps only values above a's smallest;
* a value that fits in only one cell of a row or column is placed
  there (hidden single), and a value that fits nowhere fails.

Search then branches on the undecided cell with the fewest values
left (ties broken by inequality degree), copying the small domain
list for each guess.  Everything is deterministic, and the only
files written are the answer files described above.
"""

import os
import sys

# LESS[m]: bitmask of values strictly below m.  MORE[m]: values
# strictly above m.  Bit v (value v) is 1 << v, values run 1..8.
LESS = [0] * 10
MORE = [0] * 10
for _m in range(10):
    for _v in range(1, 10):
        if _v < _m:
            LESS[_m] |= 1 << _v
        if _v > _m:
            MORE[_m] |= 1 << _v

POPCOUNT = [bin(i).count("1") for i in range(512)]
LOWEST = [0] * 512   # smallest value present in a mask
HIGHEST = [0] * 512  # largest value present in a mask
for _mask in range(1, 512):
    _low = _mask & -_mask
    LOWEST[_mask] = _low.bit_length() - 1
    HIGHEST[_mask] = _mask.bit_length() - 1


class Puzzle:
    """Precomputed structure of one N x N puzzle."""

    def __init__(self, n, givens, inequalities):
        self.n = n
        self.cells = n * n
        full = (1 << (n + 1)) - 2  # bits 1..n
        self.start = [full] * self.cells
        for i, v in enumerate(givens):
            if v:
                self.start[i] = 1 << v
        self.peers = []
        for r in range(n):
            for c in range(n):
                ps = [r * n + cc for cc in range(n) if cc != c]
                ps += [rr * n + c for rr in range(n) if rr != r]
                self.peers.append(ps)
        self.units = []
        for r in range(n):
            self.units.append([r * n + c for c in range(n)])
        for c in range(n):
            self.units.append([r * n + c for r in range(n)])
        # smaller[i]: cells that must be greater than i.
        # larger[i]: cells that must be smaller than i.
        self.smaller = [[] for _ in range(self.cells)]
        self.larger = [[] for _ in range(self.cells)]
        for a, b in inequalities:
            self.smaller[a].append(b)
            self.larger[b].append(a)
        self.degree = [len(self.smaller[i]) + len(self.larger[i])
                       for i in range(self.cells)]


def propagate(pz, dom, queue):
    """Run deductions to a fixed point.  False on contradiction."""
    in_queue = [False] * pz.cells
    for i in queue:
        in_queue[i] = True
    head = 0
    while True:
        while head < len(queue):
            i = queue[head]
            head += 1
            in_queue[i] = False
            d = dom[i]
            if d == 0:
                return False
            if d & (d - 1) == 0:
                # Singleton: remove its value from every peer.
                for p in pz.peers[i]:
                    nd = dom[p] & ~d
                    if nd != dom[p]:
                        if nd == 0:
                            return False
                        dom[p] = nd
                        if not in_queue[p]:
                            in_queue[p] = True
                            queue.append(p)
            # i < j: j must exceed i's smallest possible value.
            above = MORE[LOWEST[d]]
            for j in pz.smaller[i]:
                nd = dom[j] & above
                if nd != dom[j]:
                    if nd == 0:
                        return False
                    dom[j] = nd
                    if not in_queue[j]:
                        in_queue[j] = True
                        queue.append(j)
            # j < i: j must stay below i's largest possible value.
            below = LESS[HIGHEST[d]]
            for j in pz.larger[i]:
                nd = dom[j] & below
                if nd != dom[j]:
                    if nd == 0:
                        return False
                    dom[j] = nd
                    if not in_queue[j]:
                        in_queue[j] = True
                        queue.append(j)
        # Hidden singles: a value fitting one cell of a unit goes
        # there; a value fitting none is a contradiction.
        placed = False
        for unit in pz.units:
            seen_once = 0
            seen_twice = 0
            for i in unit:
                d = dom[i]
                seen_twice |= seen_once & d
                seen_once |= d
            if seen_once != (1 << (pz.n + 1)) - 2:
                return False
            singles = seen_once & ~seen_twice
            if not singles:
                continue
            for i in unit:
                hit = dom[i] & singles
                if hit and dom[i] != hit:
                    dom[i] = hit
                    placed = True
                    if not in_queue[i]:
                        in_queue[i] = True
                        queue.append(i)
        if not placed:
            return True


def search(pz, dom):
    """Return a solved domain list, or None."""
    # Branch on the undecided cell with fewest values left.
    best = -1
    best_key = None
    for i in range(pz.cells):
        d = dom[i]
        if d & (d - 1):
            key = (POPCOUNT[d], -pz.degree[i])
            if best_key is None or key < best_key:
                best_key = key
                best = i
                if key[0] == 2 and pz.degree[i] >= 4:
                    break
    if best < 0:
        return dom
    d = dom[best]
    while d:
        bit = d & -d
        d ^= bit
        child = dom[:]
        child[best] = bit
        if propagate(pz, child, [best]):
            solved = search(pz, child)
            if solved is not None:
                return solved
    return None


def solve(pz):
    dom = pz.start[:]
    if not propagate(pz, dom, list(range(pz.cells))):
        return None
    return search(pz, dom)


def solve_batch(data):
    """Parse the whole batch (bytes) and return the answer text."""
    nums = list(map(int, data.split()))
    if not nums:
        return ""
    pos = 0
    total = nums[pos]
    pos += 1
    out_lines = []
    for _ in range(total):
        n = nums[pos]
        k = nums[pos + 1]
        pos += 2
        givens = nums[pos:pos + n * n]
        pos += n * n
        inequalities = []
        for _ in range(k):
            r1, c1, r2, c2 = nums[pos:pos + 4]
            pos += 4
            inequalities.append((r1 * n + c1, r2 * n + c2))
        solved = solve(Puzzle(n, givens, inequalities))
        if solved is None:
            # The brief promises a unique solution; emit givens rather
            # than crash if that promise is ever broken.
            solved = [1 << v if v else 2 for v in givens]
        for r in range(n):
            row = solved[r * n:(r + 1) * n]
            out_lines.append(" ".join(str(LOWEST[d]) for d in row))
    return "\n".join(out_lines) + "\n"


def main():
    in_dir = os.environ.get("MAKEFUN_INPUT_DIR") or "/input"
    out_dir = os.environ.get("MAKEFUN_OUTPUT_DIR") or "/output"
    names = []
    if os.path.isdir(in_dir):
        names = sorted(f for f in os.listdir(in_dir)
                       if f.endswith(".in"))
    if names:
        os.makedirs(out_dir, exist_ok=True)
        for name in names:
            with open(os.path.join(in_dir, name), "rb") as fh:
                answer = solve_batch(fh.read())
            target = os.path.join(out_dir, name[:-3] + ".out")
            with open(target, "w") as fh:
                fh.write(answer)
            os.chmod(target, 0o644)
    else:
        answer = solve_batch(sys.stdin.buffer.read())
        sys.stdout.write(answer)
    return 0


if __name__ == "__main__":
    sys.exit(main())
