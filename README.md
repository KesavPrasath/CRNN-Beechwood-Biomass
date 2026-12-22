# Autonomous Discovery of the Kinetic Reaction Pathway for Beechwood using CRNN-ODE

Code, data and results of my M.Sc. thesis (Chemical and Energy Engineering, Otto von Guericke University Magdeburg, submitted March 2026, grade 1.6). The thesis uses Chemical Reaction Neural Networks (CRNN) solved as neural ODEs to learn interpretable, semi-detailed pyrolysis kinetics for xylan and lignin, then combines them with cellulose kinetics into a mechanism for whole beechwood.

![CRNN prediction vs. TGA experiment, beechwood, 2.5 K/min](results_cat_beechwood/pred_exp_1_crop_1.png)
![Predicted species evolution, beechwood, transport-limited (lid) case](results_lid_beechwood/pred_exp_1_crop_3.png)

## Why it matters
Particle and reactor models for biomass conversion need kinetics that hold across operating conditions and that a chemist can read. Global one-step kinetics give neither. A CRNN encodes mass-action and modified Arrhenius kinetics in its structure, so every learned weight is a stoichiometric coefficient, activation energy or pre-exponential factor.

## What the thesis shows
- **Six interpretable component mechanisms** for xylan and lignin (5s5r, 6s5r, 6s6r for each) under three scenarios: intrinsic, potassium-catalysed (0.34 wt% K) and transport-limited (crucible with lid).
- **Model selection over 86 species–reaction architectures**, judged by mean absolute error on normalised mass, choosing parsimonious models over marginally lower-error ones.
- **Validation on an unseen heating rate:** trained on 2.5 and 10 K/min, validated on 5 K/min.
- **A unified beechwood mechanism** (7 species/14 reactions, extended to 8/14 and 8/17 with catalysis and secondary chemistry) assembled from the component models and validated against beechwood TGA data without retraining.
- **Potassium changes the chemistry, not only the rate:** it opens a low-barrier fragmentation channel in xylan (Ea ≈ 80 vs. 224 kJ/mol for primary depolymerisation) and suppresses lignin's melt-phase intermediate.
- **One volatile–solid secondary reaction** reproduces the 13–19% char retention seen in K-doped, transport-limited wood.
- **Known limit:** simple superposition of component kinetics shifts beechwood's main devolatilisation by roughly 50 K and needs cross-component interaction terms. The thesis discusses this and proposes fixes.

## Method
- CRNN with mass-action and modified Arrhenius structure; catalyst treated as an extra input species
- Neural ODE integrated with the stiff TRBDF2 solver (OrdinaryDiffEq.jl), gradients via DiffEqSensitivity/Zygote
- Loss: MAE on residual and volatile mass; Adam/AdamW, step-decay learning rate 5×10⁻³ → 1×10⁻⁵, gradient-norm clipping
- Secondary reactions trained with the primary weights frozen
- Experiment tracking with MLflow; settings in YAML

## Data
TGA experiments at 2.5, 5 and 10 K/min, 0 and 0.34 wt% potassium, 5 and 20 mg initial mass, with and without crucible lid. Each `data_*` folder holds the curves (`expdata_noN.txt`), heating rates (`beta.txt`) and catalyst levels (`cata_conc.txt`).

## Repository structure
| Path | Contents |
|---|---|
| `CRNNCommon.jl` | Shared CRNN model, ODE, loss and plotting functions |
| `No_catalyst_model.ipynb` | Intrinsic (no catalyst) model |
| `CRNN_catalyst_new.ipynb` | Potassium-catalysed model |
| `CRNN_catalyst_lid_MLF.ipynb` | Transport-limited (lid) model with secondary reaction, MLflow tracking |
| `config.yaml`, `config2.yaml` | Run settings (species, reactions, epochs, learning-rate schedule) |
| `data_{cat,lid}_{xylan,lignin,beechwood}/` | TGA input data |
| `results_{nocat,cat,lid}_{xylan,lignin,beechwood}/` | Prediction plots per experiment |

## Running it
Julia 1.9 with Flux, OrdinaryDiffEq, DiffEqSensitivity, BSON, YAML, Plots and DelimitedFiles. Set the run in `config.yaml`, then run the notebook for the scenario you want.

## Related publication
Chi, C., et al. (incl. K. P. Ramasamy Subramanian). Chemical reaction neural networks for semi-detailed kinetic schemes including the influence of inorganics and secondary reactions during cellulose pyrolysis. *Energy Conversion and Management* 348 (2026) 120655. This thesis extends that cellulose work to xylan, lignin and beechwood.

## Acknowledgements
Supervised by Dr. Cheng Chi and Dr. Gábor Janiga, Otto von Guericke University Magdeburg. TGA data from project collaborators.

## Author
Kesav Prasath Ramasamy Subramanian · [LinkedIn](https://linkedin.com/in/kesavrs)

## License
MIT, see `LICENSE`.
