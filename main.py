"""Multi-source Dijkstra over up to 32 directed road maps.

Reads the single file in /input/<id>.in and writes /output/<id>.out with,
per map, "<reachable_count> <sum_of_shortest_distances>" from the nearest
hub.  Standard library only; tuned for CPython startup + throughput:

* All ints are parsed in one C loop: ``list(map(int, data.split()))``.
* Adjacency is built by grouping the flat int list with ``zip(it, it, it)``
  (no per-edge index arithmetic).  For most maps edges are stored
  interleaved ``[v, w, v, w, ...]`` per node, reusing the parsed int
  objects instead of allocating a tuple or packed int per edge; the
  degree <= 4 cases (chains, grids, sparse maps) are unrolled so no
  zip iterator is created per popped node, and the general/dense
  branch also unrolls degrees 5 and 6 (the average out-degree at the
  5000-node / 25000-edge maximum).  The edge ints are read through an
  ``islice`` view instead of a slice copy when the map is large and
  near the start of the file; ``islice`` must skip the ints before
  the map one by one, so later maps in a multi-map file keep the
  slice copy (measured: unguarded ``islice`` is ~30% slower on the
  20-map practice file, guarded it is ~2-4% faster on large maps).
* The heap holds packed ints ``dist * 8192 + node`` (node < 5000 < 8192)
  when the heap is expected to be large, and plain ``(dist, node)``
  tuples for small/sparse maps where distances are large and pushes are
  few.  Small non-dense maps use tuple adjacency, which measured fastest
  there; dense small maps fall through to the interleaved layout.
* Reachable count and distance sum are accumulated as nodes are
  finalised, so there is no final scan over all N distances, and the
  search stops as soon as every node is finalised.
"""

from heapq import heapify, heappop, heappush
from itertools import islice
from os import listdir, makedirs

INF = 10 ** 18


def solve(data):
    ints = list(map(int, data.split()))
    if not ints:
        return ""
    push = heappush
    pop = heappop
    i = 1
    out = []
    oappend = out.append
    for _ in range(ints[0]):
        n = ints[i]
        m = ints[i + 1]
        s = ints[i + 2]
        i += 3
        hubs = ints[i:i + s]
        i += s
        if s > 1:
            # A repeated hub must still count once; dedupe is cheap
            # (s is small) and keeps the m == 0 / s == n shortcuts and
            # the finalised-node count correct if hubs ever repeat.
            hubs = list(set(hubs))
            s = len(hubs)
        if m == 0:
            oappend(f"{s} 0")
            continue
        if s == n:
            i += 3 * m
            oappend(f"{n} 0")
            continue
        adj = [[] for _ in range(n)]
        # islice avoids copying 3*m pointers but must skip i ints to
        # reach this map, so only use it for a large map near the
        # start of the file; otherwise the slice copy is cheaper.
        it = islice(ints, i, i + 3 * m) if m >= 10000 and i <= 3 * m \
            else iter(ints[i:i + 3 * m])
        i += 3 * m
        dist = [INF] * n
        for h in hubs:
            dist[h] = 0
        cnt = 0
        tot = 0
        if n <= 384 and m <= 8 * n:
            # Small, non-dense map: tuple adjacency + tuple heap.
            for u, v, w in zip(it, it, it):
                adj[u].append((v, w))
            heap = [(0, h) for h in hubs]
            if s > 1:
                heapify(heap)
            while heap:
                d, u = pop(heap)
                if d != dist[u]:
                    continue
                cnt += 1
                tot += d
                if cnt == n:
                    break
                for v, w in adj[u]:
                    nd = d + w
                    if nd < dist[v]:
                        dist[v] = nd
                        push(heap, (nd, v))
        elif m + m < 3 * n:
            # Sparse / chain-like map: interleaved adjacency, tuple heap
            # (distances can be huge, heap stays small).
            for u, v, w in zip(it, it, it):
                a = adj[u]
                a.append(v)
                a.append(w)
            heap = [(0, h) for h in hubs]
            if s > 1:
                heapify(heap)
            while heap:
                d, u = pop(heap)
                if d != dist[u]:
                    continue
                cnt += 1
                tot += d
                if cnt == n:
                    break
                lst = adj[u]
                if len(lst) == 2:
                    v = lst[0]
                    nd = d + lst[1]
                    if nd < dist[v]:
                        dist[v] = nd
                        push(heap, (nd, v))
                elif len(lst) == 4:
                    v = lst[0]
                    nd = d + lst[1]
                    if nd < dist[v]:
                        dist[v] = nd
                        push(heap, (nd, v))
                    v = lst[2]
                    nd = d + lst[3]
                    if nd < dist[v]:
                        dist[v] = nd
                        push(heap, (nd, v))
                elif len(lst) == 6:
                    v = lst[0]
                    nd = d + lst[1]
                    if nd < dist[v]:
                        dist[v] = nd
                        push(heap, (nd, v))
                    v = lst[2]
                    nd = d + lst[3]
                    if nd < dist[v]:
                        dist[v] = nd
                        push(heap, (nd, v))
                    v = lst[4]
                    nd = d + lst[5]
                    if nd < dist[v]:
                        dist[v] = nd
                        push(heap, (nd, v))
                elif len(lst) == 8:
                    v = lst[0]
                    nd = d + lst[1]
                    if nd < dist[v]:
                        dist[v] = nd
                        push(heap, (nd, v))
                    v = lst[2]
                    nd = d + lst[3]
                    if nd < dist[v]:
                        dist[v] = nd
                        push(heap, (nd, v))
                    v = lst[4]
                    nd = d + lst[5]
                    if nd < dist[v]:
                        dist[v] = nd
                        push(heap, (nd, v))
                    v = lst[6]
                    nd = d + lst[7]
                    if nd < dist[v]:
                        dist[v] = nd
                        push(heap, (nd, v))
                else:
                    it2 = iter(lst)
                    for v, w in zip(it2, it2):
                        nd = d + w
                        if nd < dist[v]:
                            dist[v] = nd
                            push(heap, (nd, v))
        else:
            # General / dense map: interleaved adjacency, packed-int heap.
            # Hubs have distance 0, so their packed entry is the node id.
            for u, v, w in zip(it, it, it):
                a = adj[u]
                a.append(v)
                a.append(w)
            heap = hubs
            if s > 1:
                heapify(heap)
            while heap:
                e = pop(heap)
                d = e >> 13
                u = e & 8191
                if d != dist[u]:
                    continue
                cnt += 1
                tot += d
                if cnt == n:
                    break
                lst = adj[u]
                if len(lst) == 2:
                    v = lst[0]
                    nd = d + lst[1]
                    if nd < dist[v]:
                        dist[v] = nd
                        push(heap, nd * 8192 + v)
                elif len(lst) == 4:
                    v = lst[0]
                    nd = d + lst[1]
                    if nd < dist[v]:
                        dist[v] = nd
                        push(heap, nd * 8192 + v)
                    v = lst[2]
                    nd = d + lst[3]
                    if nd < dist[v]:
                        dist[v] = nd
                        push(heap, nd * 8192 + v)
                elif len(lst) == 6:
                    v = lst[0]
                    nd = d + lst[1]
                    if nd < dist[v]:
                        dist[v] = nd
                        push(heap, nd * 8192 + v)
                    v = lst[2]
                    nd = d + lst[3]
                    if nd < dist[v]:
                        dist[v] = nd
                        push(heap, nd * 8192 + v)
                    v = lst[4]
                    nd = d + lst[5]
                    if nd < dist[v]:
                        dist[v] = nd
                        push(heap, nd * 8192 + v)
                elif len(lst) == 8:
                    v = lst[0]
                    nd = d + lst[1]
                    if nd < dist[v]:
                        dist[v] = nd
                        push(heap, nd * 8192 + v)
                    v = lst[2]
                    nd = d + lst[3]
                    if nd < dist[v]:
                        dist[v] = nd
                        push(heap, nd * 8192 + v)
                    v = lst[4]
                    nd = d + lst[5]
                    if nd < dist[v]:
                        dist[v] = nd
                        push(heap, nd * 8192 + v)
                    v = lst[6]
                    nd = d + lst[7]
                    if nd < dist[v]:
                        dist[v] = nd
                        push(heap, nd * 8192 + v)
                elif len(lst) == 10:
                    v = lst[0]
                    nd = d + lst[1]
                    if nd < dist[v]:
                        dist[v] = nd
                        push(heap, nd * 8192 + v)
                    v = lst[2]
                    nd = d + lst[3]
                    if nd < dist[v]:
                        dist[v] = nd
                        push(heap, nd * 8192 + v)
                    v = lst[4]
                    nd = d + lst[5]
                    if nd < dist[v]:
                        dist[v] = nd
                        push(heap, nd * 8192 + v)
                    v = lst[6]
                    nd = d + lst[7]
                    if nd < dist[v]:
                        dist[v] = nd
                        push(heap, nd * 8192 + v)
                    v = lst[8]
                    nd = d + lst[9]
                    if nd < dist[v]:
                        dist[v] = nd
                        push(heap, nd * 8192 + v)
                elif len(lst) == 12:
                    v = lst[0]
                    nd = d + lst[1]
                    if nd < dist[v]:
                        dist[v] = nd
                        push(heap, nd * 8192 + v)
                    v = lst[2]
                    nd = d + lst[3]
                    if nd < dist[v]:
                        dist[v] = nd
                        push(heap, nd * 8192 + v)
                    v = lst[4]
                    nd = d + lst[5]
                    if nd < dist[v]:
                        dist[v] = nd
                        push(heap, nd * 8192 + v)
                    v = lst[6]
                    nd = d + lst[7]
                    if nd < dist[v]:
                        dist[v] = nd
                        push(heap, nd * 8192 + v)
                    v = lst[8]
                    nd = d + lst[9]
                    if nd < dist[v]:
                        dist[v] = nd
                        push(heap, nd * 8192 + v)
                    v = lst[10]
                    nd = d + lst[11]
                    if nd < dist[v]:
                        dist[v] = nd
                        push(heap, nd * 8192 + v)
                else:
                    it2 = iter(lst)
                    for v, w in zip(it2, it2):
                        nd = d + w
                        if nd < dist[v]:
                            dist[v] = nd
                            push(heap, nd * 8192 + v)
        oappend(f"{cnt} {tot}")
    return "\n".join(out) + "\n"


def main():
    name = None
    for entry in listdir("/input"):
        if entry.endswith(".in"):
            name = entry
            break
        if name is None:
            name = entry
    with open("/input/" + name, "rb") as f:
        result = solve(f.read())
    out_name = name[:-3] + ".out" if name.endswith(".in") else name + ".out"
    try:
        with open("/output/" + out_name, "w") as f:
            f.write(result)
    except FileNotFoundError:
        makedirs("/output", exist_ok=True)
        with open("/output/" + out_name, "w") as f:
            f.write(result)


if __name__ == "__main__":
    main()
