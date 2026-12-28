(* ============================================================ *)
(* Verification 1: The entropy term Ψ_S and its saddle-point   *)
(* equations with regularization parameter λ                    *)
(* ============================================================ *)

(*
   Goal: Verify that extremizing the RS free energy w.r.t.
   M, q, Q gives the saddle-point equations shown in replica.tex,
   and that λ enters ONLY through the stiffness A = 2q̂ - Q̂ + βλ.

   The free energy (entropy + coupling terms) is:
   -βf = -M̂ M + q̂ q - (1/2) Q̂ Q + Ψ_S + Ψ_E

   where Ψ_S = (1/2) ln(2π/A) + (M̂² - Q̂)/(2A)
   and   A = 2q̂ - Q̂ + βλ

   Ψ_E depends only on M, q, Q through the conjugate fields,
   not directly. The saddle conditions ∂/∂M̂, ∂/∂q̂, ∂/∂Q̂
   of the entropy sector give M, q, Q in terms of the hatted variables.
*)

Print["=== Verification 1: Saddle-point equations from Ψ_S ==="];

(* Define the stiffness *)
A = 2 qhat - Qhat + beta lambda;

(* Define Ψ_S *)
PsiS = 1/2 Log[2 Pi / A] + (Mhat^2 - Qhat) / (2 A);

(* The coupling terms between hatted and unhatted variables *)
coupling = -Mhat M + qhat q - 1/2 Qhat Q;

(* Total entropy sector free energy *)
fEntropy = coupling + PsiS;

(* Saddle-point equations: ∂f/∂M̂ = 0, ∂f/∂q̂ = 0, ∂f/∂Q̂ = 0 *)
eqMhat = D[fEntropy, Mhat] // Simplify;
eqqhat = D[fEntropy, qhat] // Simplify;
eqQhat = D[fEntropy, Qhat] // Simplify;

Print["\n∂(coupling + Ψ_S)/∂M̂ = 0 gives:"];
solM = Solve[eqMhat == 0, M][[1]];
Print["M = ", M /. solM // Simplify];

Print["\n∂(coupling + Ψ_S)/∂q̂ = 0 gives:"];
solq = Solve[eqqhat == 0, q][[1]];
Print["q = ", q /. solq // Simplify];

Print["\n∂(coupling + Ψ_S)/∂Q̂ = 0 gives:"];
solQ = Solve[eqQhat == 0, Q][[1]];
Print["Q = ", Q /. solQ // Simplify];

(* Verify these match the paper's equations *)
Print["\n--- Expected from paper ---"];
Print["M = M̂/A = ", Mhat / A // Simplify];
Print["q = 1/A + (M̂² - Q̂)/A² = ", 1/A + (Mhat^2 - Qhat)/A^2 // Simplify];
Print["Q = (M̂² - Q̂)/A² = ", (Mhat^2 - Qhat)/A^2 // Simplify];

(* Check agreement *)
Print["\n--- Checking agreement ---"];
diff1 = (M /. solM) - Mhat/A // Simplify;
diff2 = (q /. solq) - (1/A + (Mhat^2 - Qhat)/A^2) // Simplify;
diff3 = (Q /. solQ) - (Mhat^2 - Qhat)/A^2 // Simplify;
Print["M difference: ", diff1];
Print["q difference: ", diff2];
Print["Q difference: ", diff3];

(* ============================================================ *)
(* Verification 2: Zero-data limit α=0                          *)
(* At α=0, all hatted variables from data vanish:                *)
(* M̂ = q̂ = Q̂ = 0, hence A = βλ                              *)
(* ============================================================ *)

Print["\n\n=== Verification 2: Zero-data limit (α = 0) ==="];

rules0 = {Mhat -> 0, qhat -> 0, Qhat -> 0};
A0 = A /. rules0;
M0 = (M /. solM) /. rules0 // Simplify;
q0 = (q /. solq) /. rules0 // Simplify;
Q0 = (Q /. solQ) /. rules0 // Simplify;

Print["At α = 0: M̂ = q̂ = Q̂ = 0"];
Print["A = ", A0];
Print["M = ", M0];
Print["q = ", q0];
Print["Q = ", Q0];
Print["\nExpected: A = βλ, M = 0, q = 1/(βλ), Q = 0"];
Print["Match A: ", A0 === beta lambda];
Print["Match M: ", M0 === 0];
Print["Match q: ", q0 === 1/(beta lambda) // Simplify];
Print["Match Q: ", Q0 === 0];

(* ============================================================ *)
(* Verification 3: Monotonicity of stiffness in λ               *)
(* At fixed conjugate fields, ∂A/∂λ = β > 0                    *)
(* ∂M/∂A < 0, ∂q/∂A < 0, ∂Q/∂A < 0 (for Q > 0)              *)
(* ============================================================ *)

Print["\n\n=== Verification 3: Monotonicity in λ (via stiffness A) ==="];

(* Using generic A as variable *)
Mfun = Mhat / Agen;
qfun = 1/Agen + (Mhat^2 - Qhat)/Agen^2;
Qfun = (Mhat^2 - Qhat)/Agen^2;

Print["∂M/∂A = ", D[Mfun, Agen] // Simplify];
Print["  = -M̂/A² (negative when M̂ > 0)"];

Print["∂q/∂A = ", D[qfun, Agen] // Simplify];
Print["  = -1/A² - 2(M̂²-Q̂)/A³"];
Print["  This is negative when M̂²-Q̂ ≥ 0 (which holds since Q < q and M̂² ≥ Q̂)"];

Print["∂Q/∂A = ", D[Qfun, Agen] // Simplify];
Print["  = -2(M̂²-Q̂)/A³ (negative when M̂²-Q̂ > 0)"];

(* ============================================================ *)
(* Verification 4: Generalization error and κ                    *)
(* ε_g = (1/2) erfc(mM/(Δ√(2q))) = (1/2) erfc(κ/(Δ√2))       *)
(* where κ = mM/√q                                              *)
(* At α=0: κ = 0, ε_g = 1/2 (random guess)                     *)
(* ============================================================ *)

Print["\n\n=== Verification 4: Generalization error at α=0 ==="];
Print["κ = mM/√q"];
Print["At α=0: M=0, so κ=0"];
Print["ε_g = (1/2) erfc(0/anything) = (1/2) erfc(0) = 1/2"];
Print["erfc(0) = ", Erfc[0]];
Print["ε_g = ", 1/2 * Erfc[0]];
Print["This confirms random-guess accuracy at α=0."];

(* ============================================================ *)
(* Verification 5: Compare with Krogh & Hertz (1992) structure  *)
(* For a linear perceptron with weight decay, the entropy term  *)
(* in the RS free energy has the SAME structure.                *)
(* The Gibbs weight integral gives:                              *)
(* ∫ dw exp(-βλ/2 w² + h w) = √(2π/(βλ)) exp(h²/(2βλ))       *)
(* This shows the stiffness is βλ (matching A when hatted=0).   *)
(* ============================================================ *)

Print["\n\n=== Verification 5: Krogh-Hertz structure comparison ==="];
Print["Single-site Gaussian integral with regularization:"];

result = Integrate[Exp[-beta*lambda/2 * w^2 + h * w], {w, -Infinity, Infinity},
  Assumptions -> {beta > 0, lambda > 0}];
Print["∫ dw exp(-βλ/2 w² + h w) = ", result];

(* The mean and variance of this Gaussian *)
meanW = D[Log[result], h] // Simplify;
Print["\n<w> = ∂ ln Z / ∂h = ", meanW];
Print["  = h/(βλ) — confirming M = M̂/A with A=βλ when only regularizer present"];

varW = D[Log[result], {h, 2}] // Simplify;
Print["<w²> - <w>² = ∂² ln Z / ∂h² = ", varW];
Print["  = 1/(βλ) — confirming q-Q = 1/A with A=βλ"];

Print["\nThis demonstrates that our entropy sector has the SAME structure"];
Print["as the classic Krogh-Hertz (1992) result."];
Print["The stiffness A = 2q̂ - Q̂ + βλ reduces to βλ when data effects vanish."];

Print["\n=== All verifications complete ==="];
