import os
from pathlib import Path


def solve_case(u, raw_sets):
    full = (1 << u) - 1
    masks = sorted(set(mask & full for mask in raw_sets if mask & full),
                   key=int.bit_count, reverse=True)
    if not masks:
        return 0 if not full else -1

    # Drop sets contained in another set.
    sets = []
    for mask in masks:
        if not any((mask & other) == mask for other in sets):
            sets.append(mask)

    union = 0
    for mask in sets:
        union |= mask
    if union != full:
        return -1

    base_count = 0
    forced_mask = 0
    while True:
        uncovered = full & ~forced_mask
        if not uncovered:
            return base_count
        counts = [0] * u
        sole = [-1] * u
        for i, mask in enumerate(sets):
            bits = mask & uncovered
            while bits:
                bit = bits & -bits
                e = bit.bit_length() - 1
                counts[e] += 1
                sole[e] = i
                bits ^= bit
        forced = next((sole[e] for e in range(u)
                       if ((uncovered >> e) & 1) and counts[e] == 1), -1)
        if forced < 0:
            break
        forced_mask |= sets.pop(forced)
        base_count += 1

    target = full & ~forced_mask
    sets = tuple(sorted(set(mask & target for mask in sets if mask & target),
                        key=int.bit_count, reverse=True))
    if not target:
        return base_count

    covers = [[] for _ in range(u)]
    blocked = [0] * u
    for i, mask in enumerate(sets):
        bits = mask
        while bits:
            bit = bits & -bits
            e = bit.bit_length() - 1
            covers[e].append(i)
            blocked[e] |= mask
            bits ^= bit
    covers = tuple(tuple(row) for row in covers)
    blocked = tuple(blocked)

    def lower_bound(uncovered):
        if not uncovered:
            return 0
        max_gain = 0
        for mask in sets:
            gain = (mask & uncovered).bit_count()
            if gain > max_gain:
                max_gain = gain
        volume = (uncovered.bit_count() + max_gain - 1) // max_gain
        selected = 0
        blocked_union = 0
        bits = uncovered
        while bits:
            bit = bits & -bits
            e = bit.bit_length() - 1
            if not (blocked_union & bit):
                selected += 1
                blocked_union |= blocked[e]
            bits ^= bit
        return max(volume, selected)

    # Greedy cover supplies a finite upper bound.
    rem = target
    upper = 0
    while rem:
        best_gain = 0
        best_mask = 0
        for mask in sets:
            gain = (mask & rem).bit_count()
            if gain > best_gain:
                best_gain, best_mask = gain, mask
        if not best_gain:
            return -1
        rem &= ~best_mask
        upper += 1

    limit = lower_bound(target)
    while limit <= upper:
        failed = {}
        seen = {}
        next_limit = upper + 1

        def dfs(uncovered, depth):
            nonlocal next_limit
            if not uncovered:
                return True
            remaining = limit - depth
            prev = seen.get(uncovered)
            if prev is not None and prev <= depth:
                return False
            seen[uncovered] = depth
            bound = lower_bound(uncovered)
            if bound > remaining:
                next_limit = min(next_limit, depth + bound)
                return False
            if failed.get(uncovered, -1) >= remaining:
                return False

            chosen = -1
            fewest = len(sets) + 1
            bits = uncovered
            while bits:
                bit = bits & -bits
                e = bit.bit_length() - 1
                count = len(covers[e])
                if count < fewest:
                    chosen, fewest = e, count
                    if count <= 1:
                        break
                bits ^= bit

            options = covers[chosen]
            used = 0
            for _ in range(len(options)):
                best_i = -1
                best_gain = 0
                for j, i in enumerate(options):
                    if (used >> j) & 1:
                        continue
                    gain = (sets[i] & uncovered).bit_count()
                    if gain > best_gain:
                        best_gain, best_i, best_j = gain, i, j
                if best_i < 0:
                    break
                used |= 1 << best_j
                if dfs(uncovered & ~sets[best_i], depth + 1):
                    return True

            failed[uncovered] = max(failed.get(uncovered, -1), remaining)
            return False

        if dfs(target, 0):
            return base_count + limit
        if next_limit > upper:
            break
        limit = next_limit
    return -1


def main():
    input_dir = Path(os.environ.get("MAKEFUN_INPUT_DIR", "/input"))
    output_dir = Path(os.environ.get("MAKEFUN_OUTPUT_DIR", "/output"))
    source = next(p for p in input_dir.iterdir() if p.is_file())
    data = list(map(int, source.read_bytes().split()))
    pos = 0
    t = data[pos]
    pos += 1
    answers = []
    for _ in range(t):
        u, m = data[pos], data[pos + 1]
        pos += 2
        raw = []
        for _ in range(m):
            k = data[pos]
            pos += 1
            mask = 0
            for value in data[pos:pos + k]:
                mask |= 1 << value
            pos += k
            raw.append(mask)
        answers.append(str(solve_case(u, raw)))
    output_dir.mkdir(parents=True, exist_ok=True)
    name = source.name[:-3] + ".out" if source.name.endswith(".in") else source.name + ".out"
    (output_dir / name).write_text("\n".join(answers) + "\n", encoding="ascii")


if __name__ == "__main__":
    main()
