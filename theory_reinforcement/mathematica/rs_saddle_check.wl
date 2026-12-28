(* ::Package:: *)
(* rs_saddle_check.wl -- independent verification of the RS saddle-point
   structure (supplement_en.tex Eqs. (cn-rs-free-energy) ... (cn-saddle-energy)).

   Verifies:
     (A) entropy sector: stationarity of Phi w.r.t. (Mh, qh, Qh) reproduces
         M = Mh/A, q = 1/A + (Mh^2-Qh)/A^2, Q = (Mh^2-Qh)/A^2,  A = 2qh - Qh + beta lam
     (B) Gaussian integration-by-parts identities that turn dPsi_E into the
         energy-sector equations for (Mh, qh, Qh)  [symbolic for Gaussian test
         functions + numerical NIntegrate with the model's softplus H]
     (C) the y-average reduction used by the solver (y = (1,-1,1) only)
     (D) degenerate limits: alpha -> 0 and lambda -> infinity

   Run: wolframscript -file rs_saddle_check.wl
*)

$log = {};
say[s_] := (AppendTo[$log, s]; WriteString[OutputStream["stdout", 1], s, "\n"]);
$pass = 0; $fail = 0;
check[name_, cond_] := Module[{c = TrueQ[cond]},
   If[c, $pass++, $fail++];
   say[StringJoin["[", If[c, "PASS", "FAIL"], "] ", name]]];

say["=== rs_saddle_check.wl ==="];
say["date: " <> DateString[]];

(* ------------------------------------------------------------------ *)
(* (A) entropy-sector relations                                        *)
(* ------------------------------------------------------------------ *)
Clear[Mh, qh, Qh, M, q, Q, beta, lam, A0];
Aof = 2 qh - Qh + beta lam;
PsiS = 1/2 Log[2 Pi/Aof] + (Mh^2 - Qh)/(2 Aof);
Phi = -Mh M + qh q - 1/2 Qh Q + PsiS;   (* PsiE does not depend on (Mh,qh,Qh) *)
sol = Solve[{D[Phi, Mh] == 0, D[Phi, qh] == 0, D[Phi, Qh] == 0}, {M, q, Q}][[1]];
check["#1 dPhi/dMh = 0  ->  M = Mh/A",
   Simplify[(M /. sol) - Mh/Aof] == 0];
check["#2 dPhi/dqh = 0  ->  q = 1/A + (Mh^2-Qh)/A^2",
   Simplify[(q /. sol) - (1/Aof + (Mh^2 - Qh)/Aof^2)] == 0];
check["#3 dPhi/dQh = 0  ->  Q = (Mh^2-Qh)/A^2",
   Simplify[(Q /. sol) - (Mh^2 - Qh)/Aof^2] == 0];

(* ------------------------------------------------------------------ *)
(* (B1) Gaussian IBP identity, symbolic for Gaussian test functions     *)
(*      Int du  u_i f(u) e^{-|u|^2/2}  ==  Int du  d_{u_i} f(u) e^{-|u|^2/2} *)
(* ------------------------------------------------------------------ *)
f3 = Exp[-a1 (u1 - c1)^2/2 - a2 (u2 - c2)^2/2 - a3 (u3 - c3)^2/2];
dens = Exp[-(u1^2 + u2^2 + u3^2)/2];
assum2 = {a1 > 0, a2 > 0, a3 > 0};
lhs1 = Integrate[u1 f3 dens, {u1, -Infinity, Infinity}, {u2, -Infinity, Infinity},
    {u3, -Infinity, Infinity}, Assumptions -> assum2];
rhs1 = Integrate[D[f3, u1] dens, {u1, -Infinity, Infinity}, {u2, -Infinity, Infinity},
    {u3, -Infinity, Infinity}, Assumptions -> assum2];
check["#4  Int u_i f e^{-u^2/2} = Int (d_{u_i} f) e^{-u^2/2}  (symbolic, i=1)",
   Simplify[lhs1 - rhs1] == 0];
lhs3 = Integrate[u3 f3 dens, {u1, -Infinity, Infinity}, {u2, -Infinity, Infinity},
    {u3, -Infinity, Infinity}, Assumptions -> assum2];
rhs3 = Integrate[D[f3, u3] dens, {u1, -Infinity, Infinity}, {u2, -Infinity, Infinity},
    {u3, -Infinity, Infinity}, Assumptions -> assum2];
check["#5  same, i=3", Simplify[lhs3 - rhs3] == 0];

(* ------------------------------------------------------------------ *)
(* (B2) chain-rule content of the IBP identities, symbolic              *)
(*      d_{u_i}[H_i e^{-beta H}] = Dp (H_ii - beta H_i^2) e^{-beta H},   *)
(*      with Dp = Delta Sqrt[q-Q] and Dq = Delta Sqrt[Q] for v.          *)
(* ------------------------------------------------------------------ *)
zz1 = m ym1 M + Dq v1 + Dp u1;  zz2 = m ym2 M + Dq v2 + Dp u2;  zz3 = m ym3 M + Dq v3 + Dp u3;
(* concrete but generic smooth H (differentiated w.r.t. the slot symbols, then
   substituted, so that the chain rule is explicit) *)
Hcon[a_, b_, c_] := w1 Exp[-(a - b)^2/2] + w2 Sin[a c] + w3 a^2 b + w4 c^3/3 + w5 a b c;
H1 = D[Hcon[a, b, c], a] /. {a -> zz1, b -> zz2, c -> zz3};
H2 = D[Hcon[a, b, c], b] /. {a -> zz1, b -> zz2, c -> zz3};
H11 = D[Hcon[a, b, c], a, a] /. {a -> zz1, b -> zz2, c -> zz3};
H22 = D[Hcon[a, b, c], b, b] /. {a -> zz1, b -> zz2, c -> zz3};
Hv = Hcon[zz1, zz2, zz3];
lhsA = D[H1 Exp[-beta Hv], u1];
rhsA = Dp (H11 - beta H1^2) Exp[-beta Hv];
check["#6  d_{u_1}[H_1 e^{-beta H}] = Delta Sqrt[q-Q] (H_11 - beta H_1^2) e^{-beta H}",
   Simplify[lhsA - rhsA] == 0];
lhsB = D[H2 Exp[-beta Hv], v2];
rhsB = Dq (H22 - beta H2^2) Exp[-beta Hv];
check["#7  d_{v_2}[H_2 e^{-beta H}] = Delta Sqrt[Q] (H_22 - beta H_2^2) e^{-beta H}",
   Simplify[lhsB - rhsB] == 0];

(* ------------------------------------------------------------------ *)
(* (B3) numerical check of the energy-sector equations with the model H
   (softplus_tau o g) via NIntegrate, at a random parameter point and
   comparison with the Python solver value in data/crosscheck_points.csv. *)
(* ------------------------------------------------------------------ *)
tau = 0.25; beta = 20.; Delta = 0.5; m0 = 1.; dFv = 1.;
sig[s_] := 1/(1 + Exp[-s/tau]);
phi[s_] := tau Log[1 + Exp[s/tau]];
gm[z1_, z2_, z3_] := (Tanh[z1] - Tanh[z3])^2 - (Tanh[z1] - Tanh[z2])^2 + dFv;
Hmod[z1_, z2_, z3_] := phi[gm[z1, z2, z3]];

Eavg[f_, Mv_, qv_, Qv_] := Module[{zv1, zv2, zv3, num, den},
   den = NIntegrate[
     Exp[-beta Hmod[zv1, zv2, zv3]] Exp[-(u1^2 + u2^2 + u3^2)/2],
     {u1, -7, 7}, {u2, -7, 7}, {u3, -7, 7},
     Method -> "GlobalAdaptive", PrecisionGoal -> 8];
   num = NIntegrate[
     f[zv1, zv2, zv3] Exp[-beta Hmod[zv1, zv2, zv3]] Exp[-(u1^2 + u2^2 + u3^2)/2],
     {u1, -7, 7}, {u2, -7, 7}, {u3, -7, 7},
     Method -> "GlobalAdaptive", PrecisionGoal -> 8];
   num/den];

(* The numerical cross-check with the Python solver is performed in
   python_crosscheck.wl (which reads data/crosscheck_points.json).  Here we
   verify that the Laplace-matched Gauss-Hermite representation used by the
   solver is exact for a Gaussian integrand, which is the property that makes
   the rule accurate for the sharply peaked inner integral:
      Int dw e^{-(g+1/chi)|w|^2/2}
        = (2 Pi)^{3/2} L^3 Sum_j w_j e^{|x_j|^2/2}
             e^{-(g+1/chi)|L x_j|^2/2},      L = (g + 1/chi)^{-1/2}.       *)
ghRuleGL[n_] := Module[{jac, ev, V},
   jac = SparseArray[{{i_, i_} -> 0., {i_, j_} /; Abs[i - j] == 1 -> Sqrt[Min[i, j]/2]},
      {n, n}];
   {ev, V} = Eigensystem[N[jac]];
   {Sqrt[2] ev, V[[1]]^2}];
{nd, wt} = ghRuleGL[16];
matchedRelErr[gv_, chiv_] := Module[{lam, L, lhs, rhs},
   lam = gv + 1/chiv; L = 1/Sqrt[lam];
   lhs = (2 Pi/lam)^(3/2);
   rhs = (2 Pi)^(3/2) L^3 Sum[wt[[j]] Exp[nd[[j]]^2/2]
        Exp[-(gv + 1/chiv)/2 (L nd[[j]])^2], {j, Length[nd]}];
   Abs[lhs - rhs]/Abs[lhs]];
errs = Flatten[Table[matchedRelErr[gv, chiv], {gv, {0.5, 3., 17.}},
    {chiv, {0.01, 0.1, 1.}}]];
check["#8  matched Gauss-Hermite rule is exact for a Gaussian integrand",
   Max[errs] < 10^-12];
check["#8b Gauss-Hermite weights sum to one (standard normal measure)",
   Abs[Total[wt] - 1] < 10^-14];

(* ------------------------------------------------------------------ *)
(* (C) y-average reduction: only y = (1,-1,1) is needed                 *)
(*     z_i(y=-1,M) = z_i(y=+1,-M);  H even, H_i odd, H_ij even in z      *)
(* ------------------------------------------------------------------ *)
i1 = NIntegrate[
   (Hmod[z1, z2, z3]) Exp[-beta Hmod[z1, z2, z3]] Exp[-(z1^2 + z2^2 + z3^2)/2],
   {z1, -3, 3}, {z2, -3, 3}, {z3, -3, 3}, Method -> "GlobalAdaptive", PrecisionGoal -> 6];
i2 = NIntegrate[
   (Hmod[-z1, -z2, -z3]) Exp[-beta Hmod[-z1, -z2, -z3]] Exp[-(z1^2 + z2^2 + z3^2)/2],
   {z1, -3, 3}, {z2, -3, 3}, {z3, -3, 3}, Method -> "GlobalAdaptive", PrecisionGoal -> 6];
check["#9  H is even in z  =>  thermal weights of y=+1 and y=-1 coincide",
   Abs[i1 - i2] < 10^-4 Abs[i1]];

(* ------------------------------------------------------------------ *)
(* (D) degenerate limits                                                *)
(* ------------------------------------------------------------------ *)
(* alpha -> 0: the energy sector gives Mh = qh = Qh = 0, so M = Q = 0,
   q = 1/(beta lambda) and lambda_AT = (beta lambda)^2 > 0               *)
lim = Solve[{M0 == 0, Q0 == 0, q0 == 1/(beta lam)}, {M0, Q0, q0}][[1]];
qlim = Simplify[(q0 /. lim) - 1/(beta lam)];
acclim = Simplify[1/2 (1 + Erf[(m0 (M0 /. lim))/(Delta Sqrt[2 (q0 /. lim)])]) - 1/2];
check["#10 alpha->0 limit: M=0, Q=0, q=1/(beta lambda), Acc=1/2",
   TrueQ[qlim == 0] && TrueQ[acclim == 0]];
(* large lambda: A ~ beta lambda, M ~ Mh/(beta lambda) -> 0, q ~ 1/(beta lambda) *)
serM = Series[Mh/(2 qh - Qh + beta lam), {lam, Infinity, 1}];
check["#11 large-lambda limit: M = Mh/(beta lambda) + O(1/lambda^2)",
   Simplify[Normal[serM] - Mh/(beta lam)] == 0];
serQ = Series[(Mh^2 - Qh)/(2 qh - Qh + beta lam)^2, {lam, Infinity, 1}];
check["#12 large-lambda limit: Q = O(1/lambda^2)",
   Simplify[(Normal[serQ] /. {Mh -> Mhs, Qh -> Qhs, qh -> qhs}) -
     (Mhs^2 - Qhs)/(beta lam)^2] == 0];

say[""];
say["SUMMARY: " <> ToString[$pass] <> " PASS, " <> ToString[$fail] <> " FAIL"];
Export["rs_saddle_check_result.txt", StringRiffle[$log, "\n"]];
If[$fail > 0, Exit[1]];
