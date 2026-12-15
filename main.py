import os
import sys

sys.setrecursionlimit(10000)


def components(adj, verts):
    comps = []
    rest = verts
    while rest:
        frontier = rest & -rest
        comp = 0
        while frontier:
            comp |= frontier
            nxt = 0
            f = frontier
            while f:
                b = f & -f
                f ^= b
                nxt |= adj[b.bit_length() - 1]
            frontier = nxt & rest & ~comp
        comps.append(comp)
        rest &= ~comp
    return comps


def bipartite_cover(adj, comp):
    """Minimum vertex cover size (= max matching, Koenig) if the
    component is bipartite, else None. Bitmask 2-colouring."""
    A = B = 0
    rest = comp
    while rest:
        cur = rest & -rest
        A |= cur
        rest &= ~cur
        side = 0
        while cur:
            nxt = 0
            f = cur
            while f:
                b = f & -f
                f ^= b
                nxt |= adj[b.bit_length() - 1]
            nxt &= comp
            if side == 0:
                if nxt & A:
                    return None
                cur = nxt & ~B
                B |= cur
            else:
                if nxt & B:
                    return None
                cur = nxt & ~A
                A |= cur
            rest &= ~cur
            side ^= 1
    match = [-1] * 40

    def augment(v, seen):
        nb = adj[v] & B
        while nb:
            b = nb & -nb
            u = b.bit_length() - 1
            nb ^= b
            if seen[u]:
                continue
            seen[u] = 1
            if match[u] < 0 or augment(match[u], seen):
                match[u] = v
                return True
        return False

    total = 0
    aa = A
    while aa:
        b = aa & -aa
        aa ^= b
        if augment(b.bit_length() - 1, bytearray(40)):
            total += 1
    return total


def max_independent_set(adj, comp):
    """Exact MIS size = maximum clique of the complement graph,
    Tomita-style branch and bound with a greedy colouring bound.
    Sparse components are relabelled by ascending degree first so
    the colouring picks low-degree (in G) vertices first; dense
    components keep their labels and build complement masks in
    O(m) instead of O(m^2)."""
    verts = []
    vv = comp
    degsum = 0
    while vv:
        b = vv & -vv
        v = b.bit_length() - 1
        vv ^= b
        verts.append(v)
        degsum += (adj[v] & comp).bit_count()
    m = len(verts)
    verts.sort(key=lambda v: (adj[v] & comp).bit_count())
    if degsum <= 20 * m:  # average degree <= 10: relabel
        pos = [0] * 40
        for i, v in enumerate(verts):
            pos[v] = i
        cadj = [0] * m
        full = (1 << m) - 1
        for i, v in enumerate(verts):
            mask = 0
            nb = adj[v] & comp
            while nb:
                b = nb & -nb
                mask |= 1 << pos[b.bit_length() - 1]
                nb ^= b
            cadj[i] = full ^ mask ^ (1 << i)
        comp = full
        order_verts = range(m)
    else:
        cadj = [0] * 40
        vv = comp
        while vv:
            b = vv & -vv
            v = b.bit_length() - 1
            vv ^= b
            cadj[v] = comp ^ adj[v] ^ b
        order_verts = verts
    # Greedy clique in the complement: a lower bound to start pruning.
    cand = comp
    best = 0
    for v in order_verts:
        if cand >> v & 1:
            best += 1
            cand &= cadj[v]
    best = [best]

    def expand(p, depth):
        order = []
        colors = []
        rest = p
        color = 0
        oa = order.append
        ca = colors.append
        while rest:
            color += 1
            avail = rest
            while avail:
                b = avail & -avail
                v = b.bit_length() - 1
                oa(v)
                ca(color)
                rest &= ~b
                avail &= ~b
                avail &= ~cadj[v]
        for i in range(len(order) - 1, -1, -1):
            if depth + colors[i] <= best[0]:
                return
            v = order[i]
            new_p = p & cadj[v]
            if new_p:
                expand(new_p, depth + 1)
            elif depth + 1 > best[0]:
                best[0] = depth + 1
            p &= ~(1 << v)

    expand(comp, 0)
    return best[0]


def solve(data):
    nums = list(map(int, data.split()))
    pos = 1
    out = []
    for _ in range(nums[0]):
        n = nums[pos]
        m = nums[pos + 1]
        pos += 2
        adj = [0] * n
        seg = nums[pos:pos + 2 * m]
        pos += 2 * m
        for u, v in zip(seg[::2], seg[1::2]):
            adj[u] |= 1 << v
            adj[v] |= 1 << u
        verts = 0
        for a in adj:
            verts |= a
        total = 0
        for comp in components(adj, verts):
            cover = bipartite_cover(adj, comp)
            if cover is not None:
                total += cover
            else:
                total += comp.bit_count() - max_independent_set(adj, comp)
        out.append(str(total))
    return "\n".join(out) + "\n"


def main():
    if len(sys.argv) > 2:  # local testing only; grading passes no args
        with open(sys.argv[1], "rb") as fh:
            result = solve(fh.read())
        with open(sys.argv[2], "w") as fh:
            fh.write(result)
        return
    name = os.listdir("/input")[0]
    with open("/input/" + name, "rb") as fh:
        result = solve(fh.read())
    stem = name[:-3] if name.endswith(".in") else name
    with open("/output/" + stem + ".out", "w") as fh:
        fh.write(result)


if __name__ == "__main__":
    main()
