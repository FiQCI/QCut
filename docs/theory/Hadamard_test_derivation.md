# Cutting gates with an ancilla on each side

**One extra qubit on each side of a cut lets every gate between two subcircuits be cut with a single decomposition at the optimal $\gamma$ for each two-qubit gate. Two CNOT gates in sequence cost $\gamma = 7$ rather than $9$, and a generic two-qubit unitary costs its optimum rather than the Mitarai-Fujii table's. Every measurement is at the end of its ancilla and no classical communication is needed. The implementation is `QCut/qpd/qpd_hadamard.py`, with the grouping in `QCut/qpd/bundle.py` and `QCut/qpd/qpd_operations.py`.**

## The decomposition

Write the part of the circuit between two subcircuits $A$ and $B$ as a sum of products of local unitaries,

$$
U = \sum_{i=1}^{m} c_i\, V_i\otimes W_i,\qquad c_i > 0,
$$

with any phase or sign put into $V_i$. Section 3.4 of [[1]](#ht-ref) gives the QPD

$$
U\rho U^\dagger
= \sum_i c_i^2\,(V_i\otimes W_i)\rho(V_i\otimes W_i)^\dagger
+ \sum_{i<j}\sum_{g\in\{0,1\}} (-1)^g\, 2c_ic_j\,
\mathrm{Tr}_{R_AR_B}\!\left[(Z_{R_A}\otimes Z_{R_B})\,\mathcal{E}^{(g)}_{ij}(\rho)\right]
$$

where $\mathcal{E}^{(g)}_{ij}$ runs a Hadamard test on each side. On side $A$ an ancilla $R_A$ starts in $\lvert 0\rangle$ and gets

1. $H$, and then $S$ if $g = 1$,
2. the select operation $\lvert 0\rangle\langle 0\rvert\otimes V_i + \lvert 1\rangle\langle 1\rvert\otimes V_j$, controlled by $R_A$,
3. $H$, and a measurement in $Z$.

Side $B$ does the same with $W_i, W_j$ on its own ancilla $R_B$, with the same $g$. The $(-1)^{b_A + b_B}$ the two measurements give is the factor $Z\otimes Z$ above. The paper sums over all $i \ne j$, but terms $(i, j)$ and $(j, i)$ have the same expectation value, its Eq. (43), so QCut keeps $i < j$ at twice the coefficient. That leaves $m^2$ terms rather than $2m^2 - m$.

The one-norm of the coefficients is

$$
\sum_i c_i^2 + \sum_{i<j} 4c_ic_j = 2\lVert c\rVert_1^2 - \lVert c\rVert_2^2 .
$$

## One gate

The Weyl decomposition writes a two-qubit gate as $(K_1\otimes K_1')\,e^{i(aXX + bYY + cZZ)}\,(K_2\otimes K_2')$, and

$$
e^{i(aXX + bYY + cZZ)} = \sum_{\alpha} u_\alpha\, \sigma_\alpha\otimes\sigma_\alpha
$$

as in the [general derivation](General_2q_derivation.md). So $c_\alpha = \lvert u_\alpha\rvert$, $V_\alpha = e^{i\arg u_\alpha} K_1\sigma_\alpha K_2$ and $W_\alpha = K_1'\sigma_\alpha K_2'$. The $\sigma_\alpha\otimes\sigma_\alpha$ are orthogonal, so $\lVert c\rVert_2 = 1$ and $\gamma = 2(\sum_\alpha\lvert u_\alpha\rvert)^2 - 1$, which is the optimum [[2]](#ht-ref).

| gate | terms | $\gamma$ | without ancillas |
| :--- | ---: | ---: | :--- |
| CZ, CX | 4 | 3 | 3 over 6 terms |
| $R_{ZZ}(\theta)$ | 4 | $1 + 2\lvert\sin\theta\rvert$ | same over 6 |
| SWAP, iSWAP | 16 | 7 | 7 over 34 and 30 |
| generic $SU(4)$ | 16 | optimal | above optimal, 58 terms |

## Several gates

If $U = \sum_i a_i V_i\otimes W_i$ and $U' = \sum_j b_j V'_j\otimes W'_j$, then $U'LU$ with $L = L_A\otimes L_B$ local is $\sum_{ij} a_ib_j (V'_jL_AV_i)\otimes(W'_jL_BW_i)$. So every gate between the same two subcircuits, with the gates between them, has a decomposition whose coefficients are the products of the gates' own. The select operation then factorises into one per gate, all controlled by the same ancilla, and the local gates in between are left as they are.

For $k$ gates

$$
\gamma = 2\prod_{s=1}^k \lVert c^{(s)}\rVert_1^2 - 1 \le \prod_{s=1}^k \left(2\lVert c^{(s)}\rVert_1^2 - 1\right),
$$

so $2^{k+1} - 1$ for $k$ CNOT gates against $3^k$, with $4^k$ terms. For parallel single-axis rotations this is the same $\gamma$ as the [joint rotation cut](Joint_rotation_derivation.md), which needs no ancillas.

| gates between the two subcircuits | with ancillas | without |
| :--- | :--- | :--- |
| CZ, local gates, CZ | $\gamma = 7$, 16 terms | $\gamma = 9$, 36 |
| CZ, CX, CZ, with local gates between | $\gamma = 15$, 64 | $\gamma = 27$, 216 |
| CX, local gates, $R_{XX}(0.9)$ | $\gamma = 6.13$, 16 | $\gamma = 7.70$, 36 |
| two generic $SU(4)$ | $\gamma = 22.2$, 256 | $\gamma = 48.4$, 3364 |

## In QCut

`CutOptions.ancilla_gate_cuts` decides where this is used. Under the default `"auto"`, the gate cuts between each pair of subcircuits are cut this way only where it costs strictly less than without ancillas, and only if the ancillas fit `max_qubits`. So a lone CZ, or parallel rotations, keep their ancilla-free decompositions. `True` cuts every pair this way and `False` never does. A group takes every gate cut between its pair, however many.

The term list has $m^2$ entries for $m = \prod_k m_k$, so it is only built when the experiment is enumerated. Sampling draws terms by name instead. Since $c_i = \prod_k c_{i_k}$, the indices are drawn one cut at a time. With probability $2(\lVert c \rVert_1^2 - \lVert c \rVert_2^2)/\phi$ a draw is an $i \ne j$ term: $i$ and $j$ are drawn independently with weights $c$, redrawn while equal, and $g$ is a fair coin. Otherwise it is an $i = j$ term, with $i$ drawn with weights $c^2$. That gives each term probability $|c|/\phi$, as the listed decomposition would.

(ht-ref)=
## References

1. A. W. Harrow and A. Lowe, *Optimal quantum circuit cuts with application to clustered Hamiltonian simulation*, PRX Quantum **6**, 010316 (2025), [arXiv:2403.01018](https://arxiv.org/abs/2403.01018).
2. L. Schmitt, C. Piveteau and D. Sutter, *Cutting circuits with multiple two-qubit unitaries*, Quantum **9**, 1634 (2025), [arXiv:2312.11638](https://arxiv.org/abs/2312.11638).
