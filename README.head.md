# hexpack

Search for dense packings of `n` congruent squares (free rotation) in a regular hexagon of side 1.
Goal: maximize the square side `s`. (Equivalent to minimizing hexagon size for unit squares.)

## Method
- Variables: centre, angle of each square, plus the common side `s`.
- Overlap measured by SAT penetration depth (min over the 4 separating axes); hexagon containment by
  support-function violation on the 6 edge normals. Penalty is squared; JAX gives exact gradients.
- Minimize `-s + mu * penalty` with L-BFGS, ramping `mu` 10 → 1e9 from random starts. Low `mu` lets squares
  "inflate" through each other, high `mu` hardens them into a jammed packing.
- Many random seeds in parallel; best kept in `results/n.json`.
- Reported `s` is shrunk by `2 * max violation` so it is (numerically) feasible.
- Sanity: n=1 gives 3-√3 = 1.26795, n=3 gives √3-1 = 0.73205.

## Usage
```
python3 -m venv .venv && .venv/bin/pip install numpy scipy jax matplotlib
.venv/bin/python run.py 11 --seeds 200     # search
.venv/bin/python report.py                 # rebuild this README
```
