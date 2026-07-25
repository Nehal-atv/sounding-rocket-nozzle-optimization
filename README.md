# Nozzle Expansion Ratio Optimization for Small Sounding Rockets

This is a self study aerospace propulsion project. I wanted to answer a real engineering question using real tools, not just read about rockets, so I built a simulation pipeline that couples NASA's own combustion chemistry software to a trajectory simulator I wrote myself, and used it to find the best nozzle shape for a small sounding rocket.

## The question

A rocket nozzle has an expansion ratio, which is just the exit area divided by the throat area. The best expansion ratio for sea level is not the same as the best one for vacuum, and a sounding rocket flies through the whole range in between during a single burn. So what expansion ratio actually gives you the best altitude once you account for the entire flight, not just one altitude extreme?

Small rockets usually just default to whatever expansion ratio matches sea level pressure, on the assumption that this is close enough to optimal. I wanted to actually check that assumption with numbers instead of just repeating it.

## What I found

For a 25 kg LOX/RP-1 sounding rocket carrying 10 kg of propellant, the best expansion ratio came out to 7.46, giving an apogee of 27.41 km. The simple sea level matched value (9.04) only does 0.2 percent worse. So the "rule of thumb" design turns out to already be very close to optimal at this scale.

The optimal expansion ratio moves higher as the rocket gets bigger. For a 40 kg propellant load, it shifts up to about 15.

I also ran a Monte Carlo study, simulating 3000 flights with randomly varied propellant mass, drag, burn time, and specific impulse, based on realistic manufacturing tolerances. The apogee ended up varying by about plus or minus 4 km just from that uncertainty, which is bigger than the entire gain available from optimizing the expansion ratio in the first place. But the best expansion ratio itself barely moved across all 3000 simulated flights, staying between 6.8 and 8.1 almost every time.

So the takeaway is: chasing the perfect nozzle shape is not where the effort should go for a small rocket like this, but you can still reliably pick a good expansion ratio ahead of time without needing to optimize it exactly.

## How the project is organized

```
paper/          the full research paper, written in LaTeX, IEEE conference format
code/           every Python script used to run the simulations
figures/        every plot used in the paper, generated directly from the code
data/           the raw numerical output from each simulation phase (.npz files)
```

## The simulation pipeline

The project runs in phases, each one building on the last.

**Phase 1, thermochemistry.** Uses `rocketcea`, a Python wrapper around NASA's CEA software, to compute specific impulse and exit pressure for LOX/RP-1 across a range of expansion ratios. I checked this against Sutton's Rocket Propulsion Elements textbook and matched published values within 0.5 percent.

**Phase 2, trajectory integrator.** A 1D vertical physics simulator I wrote using SciPy, including a simplified atmosphere model based on the US Standard Atmosphere.

**Phase 3, the main sweep.** Combines Phase 1 and Phase 2 to find the apogee optimal expansion ratio, swept across different propellant masses.

**Phase 4a, realistic drag.** Replaces the constant drag coefficient with a Mach dependent one, closer to how a real slender rocket airframe behaves.

**Phase 4b, Monte Carlo.** Runs thousands of trajectories with randomized inputs to check how reliable the optimal expansion ratio actually is under real world uncertainty.

## Tools used

Everything here is free and open source. Python 3, `rocketcea` for the NASA CEA interface, NumPy and SciPy for the numerical work, Matplotlib for the figures, and LaTeX (via Overleaf) for the paper itself.

## Running it yourself

```bash
pip install rocketcea numpy scipy matplotlib

python code/phase1_cea_propellant.py
python code/phase2_trajectory_1d.py
python code/phase3_eps_sweep.py
python code/phase4a_drag_mach.py
python code/phase4b_monte_carlo.py
```

Run them in this order since later phases load data saved by earlier ones. Phase 4b takes about a minute since it runs 3000 trajectory simulations.

## The paper

The full writeup, with all the methodology, validation, results, and discussion, is in `paper/conference_101719.tex`. It compiles in Overleaf using the IEEE conference template.

## Where this stands

This is a hobby project, done outside of school, as a way to actually learn how propulsion and trajectory simulation work by building something real instead of just reading about it. I validated everything I could against published values before trusting any of my own numbers. The paper is honest about its limitations: it's a 1D model, it assumes equilibrium combustion, and it only looks at one propellant combination. The next step I'm planning is validating the trajectory model against RocketPy, a proper 6 degree of freedom simulator used by university rocketry teams.

If you spot an error or have feedback, open an issue. I'm still learning this.

## License

MIT License. Use this code however you want, just keep the attribution.
