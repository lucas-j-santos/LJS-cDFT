# LJS-cDFT: A classical Density Functional Theory package

## Express installation

```
pip install git+https://github.com/lucas-j-santos/LJS-cDFT.git
```

* online example
> [example 1 hue br](https://colab.research.google.com/drive/18kc-Zf7j6NrU2tzbMjIfCEVd8-WEP5-i?usp=sharing)

## Local dev installation

```
git clone https://github.com/lucas-j-santos/LJS-cDFT.git

cd LJS-cDFT
pip install -e .
```
## Neural correction (experimental)

`cdft/neural.py` adds a neural weighted-density correction to the LJS functional,
`F_exc = F_FMT + F_MF + F_WDA + ∫ rho_avg(r) g_theta(n3, eta_1..eta_K, eps/T) dr`,
usable on the 1D (`neural_dft1d`) and 3D (`neural_dft3d`) grids with the same network.
An untrained network reproduces the baseline exactly. Training targets:

* `profile_loss`: c1 = ln rho + beta V_ext - beta mu on reference (GCMC) profiles;
* `bulk_pair_loss`: bulk direct correlation c(k) from g(r) (pair-correlation matching);
* `bulk_eos_loss`: excess chemical potential of the uniform fluid.

```
python tests/test_neural.py                  # consistency checks (1D = 3D slab, sum rules)
python examples/neural_correction_demo.py    # teacher-student pipeline test on CPU
```

### Training on GCMC profiles

`tools/gcmc_planar` holds a grand-canonical MC code for the LJ fluid in a planar
external potential, writing density profiles on the `neural_dft1d` grid.
`examples/train_neural_gcmc.py` trains the correction on them by c1 matching
(no DFT solve inside the training loop). See `tools/gcmc_planar/README.md`.

```
cd tools/gcmc_planar && gcc -O3 -march=native -o gcmc_planar gcmc_planar.c -lm && cd ../..
python tools/gcmc_planar/generate_gcmc_data.py --sigma 3.73 --epsilon 148 \
    --temps 150 180 240 300 --n-per-T 100 --out data/gcmc --jobs 8
python examples/train_neural_gcmc.py --data data/gcmc --out neural_gcmc.pt --check 8
python tests/test_gcmc_planar.py             # ideal-gas and bulk-MBWR checks of the MC code
```
