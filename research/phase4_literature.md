# Phase 4 literature check

Every arXiv ID below was confirmed by an exact-title match in the alphaXiv index on 2026-12-17.
The arXiv export API is blocked from this machine, so alphaXiv was the only lookup route.
Papers marked "read" were opened and the cited points come from their text.

| ID | Title | Why it matters for Phase 4 | Read |
|---|---|---|---|
| 1606.07453 | Heat-bath Configuration Interaction (Holmes, Tubman, Umrigar) | Our `hb` baseline. Candidate screen max \|H_IJ c_J\|. | no |
| 1610.06660 | Semistochastic Heat-bath CI (Sharma et al.) | Standard HCI + PT2 correction. | no |
| 1603.02686 | A deterministic alternative to the FCIQMC method (ASCI, Tubman et al.) | Fixed-size space that keeps the top determinants each step and drops the rest. Prior art for any fixed-size swap step (our Arch E). | no |
| 2302.11320 | Quantum-Selected Configuration Interaction (Kanno et al.) | QSCI. | no |
| 2405.05068 | Chemistry Beyond the Scale of Exact Diagonalization on a Quantum-Centric Supercomputer | IBM SQD with configuration recovery. Our `plain` baseline follows it. | no |
| 2501.07231 | Critical Limitations in Quantum-Selected Configuration Interaction Methods | Sampling the ground state is inefficient next to HCI. | no |
| 2612.20207 | Understanding the origins of fixed-budget energy gains in sample-based quantum chemistry (Brabec, Veis) | Refinement keeps the top d across old and new determinants, so spaces are not nested. One refinement step from a single determinant matches sampled starts within 0.5 mEh in Cu2. Quantum-input gains must be read at k=0 or k=1. | yes |
| 2611.12672 | Quantum Residual Exploration for Selected CI (Quantinuum, NVIDIA, RIKEN) | Fixed final budget. CEN2, a collective second-order score over a candidate pool, admits determinants with zero direct residual. HCI+CEN2 beats HCI ranking by 29.16 vs 16.46 mHa lowering at H12 1.8 Å. Prior art for joint selection (our Arch D). | yes |
| 2612.18880 | AI-enhanced sampling efficiency in SQD (IBM) | SERL, RL on SQD energy. | no (abstract only) |
| 2611.16080 | TGen-SQD | Transferable configuration generator. | no (abstract only) |
| 2606.24332 | Enhancing quantum-classical CI methods using a neural-network classifier | Learned determinant classifier for SCI. Prior art for Arch B/C. | no |
| 2608.05314 | ML for SQD: a review | Survey, classical-simulability frontier. | no |
| 1605.03590 | Elucidating Reaction Mechanisms on Quantum Computers (Reiher et al.) | Site motivation only. | no |
