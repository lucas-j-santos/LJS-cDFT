# gcmc_planar: GCMC training data for the neural correction

Grand-canonical Monte Carlo of the Lennard-Jones fluid in a planar external
potential V_ext(z). The output density profiles are the training data of
`cdft.neural` (c1 matching, `examples/train_neural_gcmc.py`).

## Build

```
gcc -O3 -march=native -o gcmc_planar gcmc_planar.c -lm
```

## What the program does

* Box Lx × Ly × Lz, periodic in all directions. V_ext is a table of `nz` values (K)
  on the planar `dft1d` grid: cell j covers [j dz, (j+1) dz), dz = Lz/nz, centre
  `dft1d.z[j]`. `inf` excludes a cell (hard walls).
* LJ truncated at `rc` (default 3σ) plus the planar long-range correction of
  Janeček (J. Phys. Chem. B 110, 6264, 2006), computed from the running-average
  profile. With it the MC fluid approximates the full LJ fluid, which is what
  the LJS functional (two-Yukawa fit of the full attraction + MBWR) describes.
  `tail=0` gives truncated LJ instead. In the bulk checks below, the density at
  the MBWR chemical potential came out 3.5–5 % low without the correction.
* Chemical potential in the LJS-cDFT convention (Λ = 1 Å): the activity is
  exp(βμ) Å⁻³, the ideal gas has ρ = exp(βμ − βV_ext), and
  βμ = ln(f/(k_B T)·10⁻³⁰) for a fugacity f in Pa.
* Moves: displacement 50 %, insertion 25 %, deletion 25 %; one cycle is max(20, N)
  moves. The step size is tuned only during equilibration.
* Start: empty box, or with `init_rho=` (1/Å³) a simple cubic lattice of at least
  that density (sites in excluded cells skipped). Liquid states need it: from an
  empty box, a state between coexistence and the vapour spinodal stays a
  supersaturated vapour for the whole run (bulk check at 150 K, ρ*=0.704 target:
  0.037 from empty, 0.703 from the lattice).
  `init_profile=` (nz densities) thins such a lattice to a given ρ(z), e.g. the
  local-density approximation of the profile.
* Crystal detector: Steinhardt q6 with the ten Wolde–Frenkel bond criterion
  (neighbours within 1.5σ, bond if q̂6(i)·q̂6(j)* > 0.7, solid-like with ≥ 6
  bonds), sampled every `order_every` production cycles. Checks: fcc at
  T* = 0.7, ρ* = 0.96 gives 0.998; liquids at T* = 0.7–2.0 give ≤ 0.003.
* Output: header `# key = value` (inputs, ⟨N⟩ and its block averages
  `N_blocks`, acceptances, `solid_frac`, `solid_max` = largest solid-like
  fraction over σ-wide windows, CPU time), then columns z, ρ, ρ standard error
  over the production blocks, V_ext, solid-like fraction.

## Generating a data set

```
python generate_gcmc_data.py --sigma 3.73 --epsilon 148 --temps 150 180 240 300 \
    --n-per-T 100 --out ../../data/gcmc --jobs 8
```

For each sample: a random V_ext (`cdft.neural.random_planar_potential`: Fourier
modes, linear segments and, with probability 0.5, a hard wall), and βμ from a
target bulk density ρ* drawn in `--rho-star-range` (MBWR). Below the MBWR T_c,
ρ* is drawn only outside the binodal widened by `--binodal-margin` (default 0.01):
inside it the MBWR μ comes from the van der Waals loop and the GCMC ends in
another phase than the stored `rho_b` (`--allow-two-phase` restores the old
sampling). Targets with ρ* > `--init-dense-above` (default 0.31 ≈ ρ_c*) start
from a lattice at ρ_b. Each profile ends up as
an `.npz` that `cdft.neural.load_profile` reads, plus `rho_err`, `rho_b` and the
run settings.

On a cluster: `generate_gcmc_data.py prepare ...` writes `commands.txt` (one run
per line, for a job array). After the runs, `generate_gcmc_data.py collect
--sigma ... --epsilon ... --out ...` converts the outputs.

### Low temperatures (`--mu-sampling coex`)

Down to T* = 0.7 (the MBWR limit, just above the LJ triple point T* ≈ 0.69)
drawing ρ* does not work: at T* = 0.7 the stable liquid only spans
ρ* = 0.843–0.854 and the vapour ρ* < 0.002. Use

```
python generate_gcmc_data.py --mu-sampling coex --sigma 3.73 --epsilon 148 \
    --temps 103.6 111 118.4 133.2 --n-per-T 100 --prod 400000 \
    --out ../../data/gcmc_lowT --jobs 24
```

* βμ = βμ_coex(T) + d, d uniform in `--dbmu-range` (default −1.5 to 1), capped
  at bulk freezing d_f (Khrapak & Morfill 2011 freezing line with the MBWR;
  d_f = 0.29 at T* = 0.7, 1.86 at T* = 0.8).
* Start from the LDA profile ρ_MBWR(d − βV(z)) (`init_profile`).
* Attractive wells can still freeze. `collect` moves the profiles with
  `solid_max > --max-solid` (0.1) or with a jump of N between the halves of
  production to `rejected/` (with `reasons.json`).
* Pilot at T* = 0.7 (12 samples): 9 with liquid regions, 3 vapour only, 1
  frozen and rejected (solid_max = 0.82). At T* = 0.8 all 12 had liquid
  regions and none froze. A stricter cap (`--freeze-cap lda`, no σ-scale region
  above freezing in the LDA) left every box empty at T* = 0.7: the LDA ignores
  the interface cost of condensing in a finite well.
* Full run (T* = 0.7, 0.75, 0.8, 0.9; 100 each): 377 kept, 23 frozen and
  rejected (9, 8, 5, 1 from the lowest T up). Kept profiles have
  solid_max ≤ 0.085, rejected ones mostly > 0.5.
* **Capillary hysteresis.** At T* = 0.7, 5 of 6 tested potentials stay in a
  much emptier state when started from an empty box (N 45–99 % lower, no drift
  over production); at T* = 0.75 none of 6 did. Both branches are equilibrium
  states for c1 training; the empty-box one is the adsorption branch a GCMC
  isotherm follows. `--branches empty` runs it with the same V_ext and μ
  (names end in `a`), `--branches both` runs both:

  ```
  python generate_gcmc_data.py --mu-sampling coex --branches empty --sigma 3.73 \
      --epsilon 148 --temps 103.6 --n-per-T 100 --prod 400000 --seed 1 \
      --out ../../data/gcmc_lowT_ads --jobs 24
  ```
* Adsorption branch at T* = 0.7 (100 potentials): 91 kept, 9 frozen (8 of
  them the potentials that also froze from the LDA start). Of 90 pairs, 30
  differ from the LDA branch by more than 20 % in N, 57 agree within 2 %.
* Train on all sets:
  `train_neural_gcmc.py --data data/gcmc data/gcmc_lowT data/gcmc_lowT_ads`.
  The DFT check uses FIRE (Anderson as fallback): at low T Anderson mixing
  stalls or diverges on some profiles.

### Choices that matter

* **Same Hamiltonian as the DFT.** σ and ε of the fluid in the MOF force field
  (e.g. methane TraPPE-UA σ = 3.73 Å, ε/k_B = 148 K). Keep the tail correction on.
* **Temperatures.** T* = T/ε ≥ 0.7 (lower limit of the MBWR EOS in the base functional).
  Cover the range you will use in the MOFs, plus some supercritical states.
* **Grid.** `nz` and Lz must be the `points` and `system_size` of `neural_dft1d`
  in training. 0.05σ is a reasonable spacing (default). The network is local, so
  the trained model is then used on any grid, including the 3D MOF grids.
* **Box.** Lx, Ly ≥ 2 rc. Defaults: Lz = 20σ, Lx = Ly = 8σ.
* **Statistics.** c1 = ln ρ amplifies noise where ρ is small. Check `rho_err`. The
  training script weights each point by the inverse variance of ln ρ and prints
  the "noise floor", the loss a perfect model would have. If the base functional
  is already at the noise floor, run longer before training.
* **Cost.** CPU time grows with ⟨N⟩. The dense-liquid runs dominate, roughly N²
  per cycle for small boxes, and are the ones to budget for.
