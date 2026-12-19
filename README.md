**Samples**

$\rm{He}$ $\rm{1s^2}$  $^1S$ ---- Trained E: $-2.903723$ $\rm{Ha}$ ($0.000001$ $\rm{Ha}$ from exact value)
![fig1](./outputs/He_1s1s_1S__-2.903723.png)


$\rm{He}$ $\rm{1s3d}$  $^3D$ ---- Trained E: $-2.055632$ $\rm{Ha}$ ($0.000004$ $\rm{Ha}$ from exact value)
![fig2](./outputs/He_1s3d_3D__-2.055632.png)


$\rm{He}$ $\rm{1s4d}$  $^3D$ ---- Trained E: $-2.030311$ $\rm{Ha}$ ($0.000978$ $\rm{Ha}$ from exact value)
![fig3](./outputs/He_1s4d_3D__-2.030311.png)


$\rm{He}$ $\rm{1s3p}$  $^1P$ ---- Trained E: $-2.055003$ $\rm{Ha}$ ($0.000143$ $\rm{Ha}$ from exact value)
![fig4](./outputs/He_1s3p_1P__-2.055003.png)


$\rm{He}$ $\rm{1s2s}$  $^1S$ ---- Trained E: $-2.145960$ $\rm{Ha}$ ($0.000014$ $\rm{Ha}$ from exact value)
![fig4](./outputs/He_1s2s_1S__-2.145960.png)


$\rm{He}$ $\rm{1s4f}$  $^1F$ ---- Trained E: $-2.031162$ $\rm{Ha}$ ($0.000093$ $\rm{Ha}$ from exact value)
![fig4](./outputs/He_1s4f_1F__-2.031162.png)


--------------------------------------------------------------

**Introduction**

This is a Physics-Informed Neural Network (PINN) based on PyTorch that trains wavefunction models to solve Schrödinger equation within Helium-like atoms/ions.

It works on various states $1\mathrm{s}nL$ with different atomic numbers ($Z$, `Config.Z`), principle quantum numbers ($n$, `Config.principle_n`), total angular momenta ($L$, `Config.L`), or spin multiplicities ($1$ or $3$, `Config.symmetry` (`=-1` or `=+1`)). Yet, it only supports $L_z = 0$ case.

The PINN `HeliumPINN` consists of 3 layers and 3 additional parameters: energy eigenvalue $E$ or `.E` and decay rates $\alpha_1, \alpha_2$. (In the PINN, the actual decay parameters being trained are `.delta1` `.delta2`, which keep $\alpha_1-0$ and $\alpha_2-\alpha_1$ positive, by defining the two differences as `softplus(delta1)` and `softplus(delta2)`.) Its output includes `u_NN` and `g`, which construct a exponential correction factor $g e^{u_{NN}}$.

The ansatz achieves swapping symmetry by adding $\phi(\vec{r_1},\vec{r_2})$ and $\pm \phi(\vec{r_2},\vec{r_1})$ together, 
where $\phi(\vec{r_a},\vec{r_b})$ is $R_L(\vec{r_a}) g(r_a, r_b, r_{ab}) e^{-\alpha_1 r_a - \alpha_2 r_b + u_{NN}(r_a, r_b, r_{ab})}$.

--------------------------------------------------------------

There are multiple types of loss functions to choose from (`LossSystem.rms_loss`, `.weighted_rms_loss`, `.rayleigh_loss`, `.hybrid_loss`), where the last two are also based on variational method. The `.hybrid_loss` is this most accurate as far as I have tested, and is the default

In additon, the code uses an orthogonal loss function (`LossSystem.__mul__`) to compute higher excited states where there is degeneracy. You can adjust the `Config.ortho_punishment` to control how impactive orthogonality is in the training process. You can also set `Config.ortho_puni_adaptivity` to `True` to let `.ortho_punishment` adapt to the conditions.

--------------------------------------------------------------

After training, the code will generate a Metropolis-Hastings sample of electron cloud, which is used both for Monte-Carlo estimation of expected energy and for the visualisation.

--------------------------------------------------------------

The configuration of an experiment is stored in a `Config` instance. You will provide a `state_cfg` argument in `Config()` to specify the physics conditons. The `state_cfg` argument is a quadruple of (nucleus, principle n, orbit, multiplet).
You can also toggle other arguments to edit the training method, such as `init_E`, `steps`, `batch_size`, etc. (refer to `configs.py`.)

You can run the code simply by using the `quick_start()` in `main.py`, which has built-in initialisation of `Config` and automatically determines necessary orthogonal states before training the specifed one. You can customise the configurations by changing its arguments the same way you change those in `Config()`.

--------------------------------------------------------------


**Environment**

python 3.12

torch 2.6.0+cu124

matplotlib 3.9.1

numpy 2.5.5

