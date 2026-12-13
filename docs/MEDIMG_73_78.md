# MEDIMG-73–78: mixed-order native time exchange and phase acceptance

Stacked on MEDIMG-67–72, whose actual full-cap BE three-domain result (49124459107) passed four windows and same-partition replay. Do not count it as new evidence. New driver links the merged EONCardioCoupling e60a79b86fad0c66568ba2231f661c72032e9ca6 with the same pinned native EONSim and 0D/1D revisions and exact overlays. Four nonuniform dyadic steps 4/2048, 3/2048, 5/2048, 4/2048 s avoid accumulated-clock slivers; BDF2 ratio <2. Run BDF2 and generalized-alpha rho_infinity=.5 in 3D, each with native BE startup, one/two ranks and accepted-state replay. The other domains retain their original native BE / FV integration; macro interface pressures are held. This is not uniform second-order time integration of all three domains.

73: explicit reviewed nonuniform temporal schedule; 74: actual native BDF2 full-cap closed ring; 75: native generalized-alpha full-cap ring; 76: independent stage/increment/rate and pressure-power audit; 77: exact accepted phase grid and named state-channel periodic gate; 78: native restart and MPI temporal receipt comparison.

## Do not confuse the three volume/work quantities

For BDF2 with ratio r=h/h_old, the accumulated integral z follows
((1+2r)/(1+r)) * Delta z - (r^2/(1+r))*Delta z_old = h*q_stage.
For generalized alpha, q_stage=(1-alpha_m)*rate_old+alpha_m*rate_new and Delta z=h*((1-gamma)*rate_old+gamma*rate_new).
The same equations apply to pressure power, independently of volume.

The raw pressure-work defect at a mixed-order interface can be nonzero even with identical held pressure and balanced integrated volume, because the 3D recurrence carries past pressure power. Record raw work imbalance and the independently predicted history contribution, not p_end*Delta V as native high-order work. The auxiliary history-corrected ledger is a consistency check, not proof of total mechanical energy conservation. No tolerance relaxation of previous BE tests. The accepted HDF5 endpoint area and flux are still independently integrated, but are not substituted for the alpha stage flow. The independent time ledger checks every raw native integral and rate.

Phase acceptance requires complete accepted phase grids and explicitly named channels with unit-aware floors; it rejects missing phases and nonconsecutive stable cycles. This is a supplied-state observation criterion, not actual physiological cycle convergence. No patient data, native whole-system second-order proof, arbitrary moving-port or full cardiac-period claim. Actual CI receipts are required before accepting the new native runtime.
