# IMZA120R034M2H thermal transient (Pulsim)

## Scope
- Device: Infineon IMZA120R034M2H, 1200 V, 34 mOhm, CoolSiC G2.
- IV condition: Tj=25 C, VGS=18 V, tp=20 us.
- Current profile: linear ramp from 0 A to 200 A.
- Ramp durations: 20 us, 80 us, 200 us, 1 ms.
- Thermal boundary: case temperature Tc fixed at 25 C.
- Thermal model: four-stage Foster ZthJC maximum model from the Infineon datasheet.

## IV data correction and validation
The source digitization bundle for IMZC120R034M2H labels the current-axis maximum as 500 A, while the original datasheet output-characteristic graph is clearly 0-200 A. The extracted current points were therefore multiplied by 200/500 = 0.4 before use. The 20 A anchor uses VDS=0.68 V, consistent with the datasheet typical RDS(on)=34 mOhm at VGS=18 V and Tj=25 C. The graph trace ends at approximately 192.1 A; the final 192.1-200 A interval is linearly extrapolated and flagged in the output CSV.

The IMZC part is the high-creepage TO-247-4 package variant. The official IMZA datasheet shows the same 34 mOhm G2 output-characteristic family and the same published junction-to-case Foster parameters. The digitized IV source and exact package designation are therefore kept explicit rather than silently treated as the same OPN.

## Thermal model
| Stage | Rth (K/W) | tau (s) | Cth=tau/Rth (J/K) |
|---|---:|---:|---:|
| 1 | 0.026 | 9.048e-6 | 0.000347999 |
| 2 | 0.065 | 1.430e-4 | 0.002200000 |
| 3 | 0.234 | 1.742e-3 | 0.007444444 |
| 4 | 0.286 | 9.815e-3 | 0.034318182 |
| Sum | 0.611 | | |

## Open-source simulator
Uses Pulsim 3.0.1 (MIT), `FosterStage`, `predict_zth_curve`, and `compute_temperature(..., piecewise_linear=True)`.
