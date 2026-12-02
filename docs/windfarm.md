# Wind-farm layout as a maximum-weight independent set

A wind farm is built on a site with a fixed set of candidate positions for turbines. A turbine extracts energy from the wind and leaves a slower, turbulent wake behind it, so a turbine placed in another's wake produces less power, and two turbines placed too close interfere and are not allowed at all. Choosing which candidates to build on, so that the farm produces the most power, is the wind-farm layout optimisation problem. This page states the physics the committed instances use, the approximation that turns the problem into a maximum-weight independent set, and what that approximation leaves out.

## The wake of one turbine

The instances on the Mosetti grid use the Jensen wake model (Jensen 1983; Katić, Højstrup, and Jensen 1986). Behind a rotor of diameter D with thrust coefficient C<sub>T</sub>, the wake is a cone whose radius grows linearly with the downwind distance x,

r<sub>w</sub>(x) = D/2 + k x,

where k is the wake-decay constant (0.075 onshore). Inside the cone the wind speed is reduced from the free-stream speed U<sub>0</sub> by the fraction

δ(x) = (1 − √(1 − C<sub>T</sub>)) · (D / (D + 2 k x))<sup>2</sup>,

which is largest just behind the rotor and decays as the wake widens. Outside the cone the wind is undisturbed. The power a turbine produces grows as the cube of the wind speed it meets; the Mosetti instances use P = 0.3 V<sup>3</sup> kW, so a turbine in the free stream at 12 m/s produces 518.4 kW.

The IEA37 sites use the Gaussian deficit of Bastankhah and Porté-Agel (2014) in the simplified form of the IEA Wind Task 37 case study (Baker et al. 2019), with the case study's own 3.35 MW turbine, its power curve, and its wind rose of 16 directions.

## From layout to graph

Each candidate position becomes a vertex of a graph. Two kinds of information are attached.

- **The spacing rule becomes an edge.** Two candidates closer than the minimum spacing are joined by an edge, so a layout that respects the spacing rule is a set of vertices with no edge between any two of them: an independent set.
- **The power a turbine would produce at a candidate becomes the vertex weight.** The total power of a layout is then the sum of the weights of the chosen vertices.

The best layout is therefore the independent set of largest total weight, the maximum-weight independent set. As an optimisation problem over binary variables x<sub>i</sub> (1 if candidate i is built on),

maximise Σ<sub>i</sub> w<sub>i</sub> x<sub>i</sub> subject to x<sub>i</sub> + x<sub>j</sub> ≤ 1 for every edge (i, j),

and the quantum and annealing solvers receive it as a QUBO, maximise Σ<sub>i</sub> w<sub>i</sub> x<sub>i</sub> − λ Σ<sub>(i,j)</sub> x<sub>i</sub> x<sub>j</sub> with λ = max<sub>i</sub> w<sub>i</sub> + 1, which is large enough that no maximiser keeps a violated edge (proof in `reduction/reformulate.py`).

## The approximation, stated plainly

In the real problem a turbine's power depends on which other turbines stand upwind of it, so the cost couples every pair of chosen sites and is not a sum of fixed weights. The committed instances replace that coupling by its expectation: every site upwind of a candidate is taken to be occupied with a fixed probability p, the deficits are added (linear superposition), and the resulting expected power is the candidate's weight. The weight then no longer depends on the layout chosen, which is what makes the problem an independent set. On the Mosetti grid p = 0.3, the fill fraction of Grady, Hussaini, and Abdullah (2005), 30 turbines on 100 sites; on the IEA37 sites p is the case study's turbine count over the number of candidates. The exact wake interaction of a chosen layout, which the case study evaluates with deficits combined in quadrature, is not what these instances optimise.

The same mapping, with the same simplifications, is used in recent quantum studies of the problem (Nigro et al. 2025; Hancock et al. 2025).

## The committed sites

**The Mosetti grid** (`problems/mosetti/`, built by `generate_mosetti.py`). The square site of Mosetti, Poloni, and Diviacco (1994): cells of 200 m, which is 5 rotor diameters for the 40 m rotor, with C<sub>T</sub> = 0.88, U<sub>0</sub> = 12 m/s, and the wind blowing along the rows. A candidate conflicts with the 8 cells around it (Chebyshev distance 1 on the grid, the King's graph), so the closest two turbines can stand is 10 rotor diameters along an axis and about 14.1 on a diagonal; the `_r2` instance widens the rule to 2 cells. The ladder runs from 10 to 320 sites, each in two versions: `_u`, where every site has the free-stream weight, and `_w`, with the wake-dependent weights above. The 100-site instances match the 10 by 10 grid of Mosetti and Grady.

**The IEA37 sites** (`problems/iea37/`, built by `generate_iea37.py` from the case-study files copied beside it). Candidates on a 130 m grid (1 rotor diameter) inside the circular boundaries of the 16-, 36-, and 64-turbine cases, of radius 1300, 2000, and 3000 m, give 317, 749, and 1669 candidates. Two candidates conflict when they are closer than the case study's minimum spacing of 2 rotor diameters (260 m). The `_w` instances let the solver build on as many candidates as it likes; the `_cs1` instances add the case study's turbine count as a cap (at most 16, 36, or 64 turbines).

## What reduction does on these graphs

On the Mosetti grid the six reduction rules leave nothing for a solver. On a King's graph the closed neighbourhood of a corner site lies inside the closed neighbourhood of each of its three neighbours, so neighbourhood dominance removes those neighbours whenever the corner is at least as heavy, which holds on every uniform rung and, with the wind along the rows, in the first row of every weighted one. Applied with the other rules until nothing changes, they settle every site of all 12 rungs, and the optimal layout is read off without a solver. The IEA37 candidates sit inside circles, so the grid is cut irregularly, and the rules remove 13.9, 11.7, and 5.8 percent of the 317, 749, and 1669 candidates; HiGHS then solves what is left to proven optimality in a few seconds. The derivation of each rule is in [algorithm.md](algorithm.md).

## Solving the farm in pieces

The circuit solvers are limited to 16 sites by default (`--qubit-budget`), so a larger farm can be split into pieces by Louvain community detection, each piece solved on its own, with the turbines that conflict where two pieces meet removed afterwards (`--split communities` on the command line, `divide_by_community` in Python). A piece larger than the limit is split again by `divide_and_conquer`. The answer depends on the seed through both the community detection and a stochastic solver. On `wflo_rect_80_w`, whose optimum is 7880.6 kW with 20 turbines, seeds 1 to 10 give, as a percentage of the optimum:

| Solver on the pieces | Mean | Lowest | Highest |
|---|---|---|---|
| `qaoa` | 93.2 | 83.6 | 99.6 |
| `qaoa-warm` | 93.0 | 83.5 | 99.4 |
| `openjij-sa` | 94.9 | 88.6 | 99.5 |
| `greedy-weight` | 97.4 | 92.9 | 99.9 |

These values were computed with openjij 0.13.0, the lowest version `pyproject.toml` accepts. The result of a stochastic solver for a given seed can change with the version of the library behind it. With openjij 0.12.1 in place of 0.13.0, `openjij-sa` gives a mean of 95.5, lowest 88.8 and highest 99.7, over the same ten seeds.

On the whole farm, without splitting, `greedy`, `greedy-weight` and `highs` reach 7880.6 kW, and `openjij-sa` at seed 1 reaches 7827.1 kW. To repeat the split with another solver or seed:

```python
from qoregraph.problems.instances import load_problem
from qoregraph.preconditioning.subgraphs import divide_by_community

farm = load_problem("problems/mosetti/wflo_rect_80_w.toml").build_graph()
for seed in range(1, 11):
    layout = divide_by_community(farm, "openjij-sa", seed=seed, qubit_budget=16)
    print(seed, round(sum(farm.nodes[v]["weight"] for v in layout), 1))
```

`python3 run.py run --instance wflo_rect_80_w --split communities --solver openjij-sa` runs seed 1.

## Running it

    python3 run.py reduce --instance wflo_rect_20_w
    python3 run.py run --instance wflo_rect_20_w
    python3 run.py compare --instance wflo_rect_10_w --solver brute-force highs openjij-sa dwave-tabu qaoa qaoa-warm --seeds 3

The first command shows how much of the site the rules settle, the second solves it, and the third puts the exhaustive search, the exact MILP, the two classical samplers, and the two QAOA variants side by side on a 10-site farm, with and without reduction.

## References

- N. O. Jensen, *A note on wind generator interaction*, Risø-M-2411 (Risø National Laboratory, 1983).
- I. Katić, J. Højstrup, and N. O. Jensen, *A simple model for cluster efficiency*, European Wind Energy Association Conference and Exhibition, Rome (1986).
- G. Mosetti, C. Poloni, and B. Diviacco, J. Wind Eng. Ind. Aerodyn. 51, 105 (1994), doi:10.1016/0167-6105(94)90080-9.
- S. A. Grady, M. Y. Hussaini, and M. M. Abdullah, Renew. Energy 30, 259 (2005), doi:10.1016/j.renene.2004.05.007.
- M. Bastankhah and F. Porté-Agel, Renew. Energy 70, 116 (2014), doi:10.1016/j.renene.2014.01.002.
- N. F. Baker, A. P. J. Stanley, J. J. Thomas, A. Ning, and K. Dykes, *Best Practices for Wake Model and Optimization Algorithm Selection in Wind Farm Layout Optimization*, NREL/CP-5000-72935 (2019); case-study files at github.com/byuflowlab/iea37-wflo-casestudies.
- L. Nigro, S. Sala, A. Amendola, and E. Prati, Adv. Quantum Technol. 8, e00358 (2025), doi:10.1002/qute.202500358.
- J. Hancock, M. Craven, C. McNeile, and D. Vadacchino, J. Quantum Comput. 7, 55 (2025), doi:10.32604/jqc.2025.068127.
