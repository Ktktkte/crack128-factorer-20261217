"""Factor up to 128 integers below 2**62, fast and deterministically.

Pipeline per number:
  1. Small prime factors (primes <= 1000) are found with primorial-chunk
     gcd batching: primes are grouped so each chunk product fits in
     62 bits, one C-level gcd per chunk skips whole groups at once, and
     only primes in a chunk that actually shares a factor get trial
     divided individually (with full multiplicity).
  2. The remaining cofactor is tested with the deterministic
     Miller-Rabin base set [2, 325, 9375, 28178, 450775, 9780504,
     1795265022], which is proven correct for every n < 2**64, so
     strong pseudoprimes and Carmichael numbers are still rejected.
  3. Composites are split with Pollard's rho in Brent's variant with
     batched gcd (256 steps per gcd, inner loop unrolled by four after
     benchmarking batch sizes and q-accumulation variants), a
     deterministic starting point
     and polynomial (x*x + 1, then x*x + 2, ... on the rare failure),
     so two runs always produce byte-identical output.  A perfect
     square shortcut (isqrt) handles squares of large primes instantly
     instead of rho-searching for a ~2**31 factor.

Duplicate inputs are factored once and cached.
"""

from math import gcd, isqrt
from os import environ, listdir, makedirs
from os.path import join

# ---------------------------------------------------------------- sieve

def _primes_upto(limit):
    sieve = bytearray(b"\x01") * (limit + 1)
    sieve[0:2] = b"\x00\x00"
    for i in range(2, isqrt(limit) + 1):
        if sieve[i]:
            step = i
            start = i * i
            sieve[start:limit + 1:step] = b"\x00" * ((limit - start) // step + 1)
    return [i for i in range(2, limit + 1) if sieve[i]]


def _chunks(primes):
    """Group primes into (product, primes) chunks with product < 2**62."""
    chunks = []
    product = 1
    group = []
    for p in primes:
        if product * p >= (1 << 62):
            chunks.append((product, group))
            product = 1
            group = []
        product *= p
        group.append(p)
    if group:
        chunks.append((product, group))
    return chunks


_CHUNKS = _chunks(_primes_upto(1000))

# ---------------------------------------------------------- Miller-Rabin

# Proven deterministic for n < 2**64 (Jim Sinclair's base set).
_BASES = (2, 325, 9375, 28178, 450775, 9780504, 1795265022)


def _is_prime(n):
    if n < 2:
        return False
    if n % 2 == 0:
        return n == 2
    d = n - 1
    s = (d & -d).bit_length() - 1
    d >>= s
    _pow = pow
    for a in _BASES:
        a %= n
        if a == 0:
            continue
        x = _pow(a, d, n)
        if x == 1 or x == n - 1:
            continue
        for _ in range(s - 1):
            x = x * x % n
            if x == n - 1:
                break
        else:
            return False
    return True


# ----------------------------------------------------------- Pollard-Brent

def _pollard_brent(n):
    """Return a nontrivial divisor of composite odd n (not a square)."""
    if n % 3 == 0:
        return 3
    c = 1
    while True:
        y = 2
        r = 1
        g = 1
        ys = y
        x = y
        while g == 1:
            x = y
            for _ in range(r >> 2):
                y = (y * y + c) % n
                y = (y * y + c) % n
                y = (y * y + c) % n
                y = (y * y + c) % n
            for _ in range(r & 3):
                y = (y * y + c) % n
            k = 0
            while k < r and g == 1:
                ys = y
                q = 1
                steps = r - k
                if steps > 256:
                    steps = 256
                for _ in range(steps >> 2):
                    y = (y * y + c) % n
                    q = q * (x - y) % n
                    y = (y * y + c) % n
                    q = q * (x - y) % n
                    y = (y * y + c) % n
                    q = q * (x - y) % n
                    y = (y * y + c) % n
                    q = q * (x - y) % n
                for _ in range(steps & 3):
                    y = (y * y + c) % n
                    q = q * (x - y) % n
                g = gcd(q, n)
                k += 256
            r <<= 1
        if g == n:
            # Backtrack one step at a time from the last batch start.
            g = 1
            while g == 1:
                ys = (ys * ys + c) % n
                g = gcd(x - ys, n)
        if g != n:
            return g
        # Degenerate polynomial for this n; retry deterministically.
        c += 1


def _factor_rest(n, out):
    """Append prime factors of n (no factor <= 1000) to out, unsorted."""
    stack = [n]
    while stack:
        m = stack.pop()
        if m == 1:
            continue
        if _is_prime(m):
            out.append(m)
            continue
        root = isqrt(m)
        if root * root == m:
            stack.append(root)
            stack.append(root)
            continue
        d = _pollard_brent(m)
        stack.append(d)
        stack.append(m // d)


def factor(n):
    """Return the sorted list of prime factors of n with multiplicity."""
    out = []
    _gcd = gcd
    for product, group in _CHUNKS:
        if n == 1:
            break
        first = group[0]
        if first * first > n:
            out.append(n)
            n = 1
            break
        if _gcd(n, product) == 1:
            continue
        for p in group:
            if p * p > n:
                break
            while n % p == 0:
                out.append(p)
                n //= p
            if n == 1:
                break
    if n > 1:
        _factor_rest(n, out)
        out.sort()
    return out


# ------------------------------------------------------------------- I/O

def main():
    in_dir = environ.get("MAKEFUN_INPUT_DIR") or "/input"
    out_dir = environ.get("MAKEFUN_OUTPUT_DIR") or "/output"
    name = None
    for entry in listdir(in_dir):
        if entry.endswith(".in"):
            name = entry
            break
    with open(join(in_dir, name), "rb") as fh:
        data = fh.read()
    values = list(map(int, data.split()))
    count = values[0]
    cache = {}
    lines = []
    for value in values[1:1 + count]:
        line = cache.get(value)
        if line is None:
            line = " ".join(map(str, factor(value)))
            cache[value] = line
        lines.append(line)
    makedirs(out_dir, exist_ok=True)
    with open(join(out_dir, name[:-3] + ".out"), "w") as fh:
        fh.write("\n".join(lines))
        fh.write("\n")


if __name__ == "__main__":
    main()
