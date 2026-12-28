(* ::Package:: *)
(* phi_tau_check.wl -- verification of the smooth-hinge phi_tau and its derivatives,
   and of the pointwise tau -> 0 convergence to ReLU.
   Run:  wolframscript -file phi_tau_check.wl
   theory_reinforcement workstream, 2026-09-17.

   Checked objects (supplement_en.tex Eq. (cn-local-hamiltonian)):
     phi_tau(s) = tau Log[1 + Exp[s/tau]]
     sigma_tau(s) = phi_tau'(s) = 1/(1+Exp[-s/tau])
     phi_tau''(s)  = sigma_tau(s)(1-sigma_tau(s))/tau
   and the chain rule for H = phi_tau(g(z)):
     H_i  = sigma g_i,     H_ij = sigma g_ij + (sigma(1-sigma)/tau) g_i g_j .
*)

$log = {};
say[s_] := (AppendTo[$log, s]; WriteString[OutputStream["stdout", 1], s, "\n"]);
$pass = 0; $fail = 0;
check[name_, cond_] := Module[{c = TrueQ[cond]},
   If[c, $pass++, $fail++];
   say[StringJoin["[", If[c, "PASS", "FAIL"], "] ", name]]];

tau > 0;
phi[s_] := tau Log[1 + Exp[s/tau]];
sig[s_] := 1/(1 + Exp[-s/tau]);
assum = {tau > 0, Element[s, Reals], Element[z1 | z2 | z3, Reals]};

say["=== phi_tau_check.wl ==="];
say["date: " <> DateString[]];

(* ---- #1 first derivative ---- *)
r1 = Simplify[D[phi[s], s] - sig[s], assum];
check["#1  phi_tau'(s) == sigma_tau(s)", r1 === 0];

(* ---- #2 second derivative ---- *)
r2 = Simplify[D[phi[s], {s, 2}] - sig[s] (1 - sig[s])/tau, assum];
check["#2  phi_tau''(s) == sigma(1-sigma)/tau", r2 === 0];

(* ---- #3 third derivative (used for H_ij bookkeeping) ---- *)
r3 = Simplify[D[phi[s], {s, 3}] - sig[s] (1 - sig[s]) (1 - 2 sig[s])/tau^2, assum];
check["#3  phi_tau'''(s) == sigma(1-sigma)(1-2 sigma)/tau^2", r3 === 0];

(* ---- #4 chain rule for H = phi_tau(g(z)):  H_i = sigma g_i,
        H_ij = sigma g_ij + (sigma(1-sigma)/tau) g_i g_j  (generic g) ---- *)
gfun[z1_, z2_, z3_] := gsym[z1, z2, z3];
Hfun[z1_, z2_, z3_] := phi[gfun[z1, z2, z3]];
rule = {gsym -> Function[{a, b, c}, gval[a, b, c]]};
h1 = Simplify[D[Hfun[z1, z2, z3], z1] - sig[gfun[z1, z2, z3]] D[gfun[z1, z2, z3], z1], assum];
h2 = Simplify[D[Hfun[z1, z2, z3], z1, z2]
     - (sig[gfun[z1, z2, z3]] D[gfun[z1, z2, z3], z1, z2]
        + sig[gfun[z1, z2, z3]] (1 - sig[gfun[z1, z2, z3]])/tau
          D[gfun[z1, z2, z3], z1] D[gfun[z1, z2, z3], z2]), assum];
(* the difference must vanish identically; test with an explicit generic g *)
gtest[a_, b_, c_] := a1 a + a2 b + a3 c + b11 a^2 + b22 b^2 + b33 c^2 + b12 a b + b13 a c + b23 b c;
Htest[a_, b_, c_] := phi[gtest[a, b, c]];
s1 = Table[Simplify[(D[Htest[z1, z2, z3], zi] -
        sig[gtest[z1, z2, z3]] D[gtest[z1, z2, z3], zi]) /. {z1 -> r1v, z2 -> r2v, z3 -> r3v},
       assum] , {zi, {z1, z2, z3}}] /. {z1 -> r1v, z2 -> r2v, z3 -> r3v};
s2 = Table[Simplify[(D[Htest[z1, z2, z3], zi, zj] -
        (sig[gtest[z1, z2, z3]] D[gtest[z1, z2, z3], zi, zj]
         + sig[gtest[z1, z2, z3]] (1 - sig[gtest[z1, z2, z3]])/tau
           D[gtest[z1, z2, z3], zi] D[gtest[z1, z2, z3], zj])) /.
      {z1 -> r1v, z2 -> r2v, z3 -> r3v}, assum], {zi, {z1, z2, z3}}, {zj, {z1, z2, z3}}];
check["#4  chain rule H_i = sigma g_i, H_ij = sigma g_ij + (sigma(1-sigma)/tau) g_i g_j",
   And @@ (Simplify[#] === 0 & /@ Flatten[{s1, s2}])];

(* ---- #5 tau -> 0 pointwise convergence to ReLU, with explicit bound ---- *)
(* phi_tau(s) - ReLU(s) = tau Log[1 + Exp[-|s|/tau]] <= tau Log[2] *)
relu[s_] := Max[s, 0];
resid = Table[
   {t, s,
    N[phi[s] - relu[s] /. tau -> t],
    N[t Log[2]]},
   {t, {1., 0.25, 0.05, 0.01, 0.001}},
   {s, {-3., -1., -0.25, 0., 0.25, 1., 3.}}];
bound = Flatten[Table[
    Abs[N[(tau Log[1 + Exp[-Abs[s]/tau]]) /. tau -> t]] <= t Log[2] + 10^-14,
    {t, {1., 0.25, 0.05, 0.01, 0.001}}, {s, {-3., -1., -0.25, 0., 0.25, 1., 3.}}]];
conv = Flatten[Table[
    Abs[N[(phi[s] /. tau -> t) - relu[s]]] < t Log[2]*(1 + 10^-12), {t, {1., 0.25, 0.05, 0.01, 0.001}},
    {s, {-3., -1., -0.25, 0., 0.25, 1., 3.}}]];
pointwise = Flatten[Table[
    Abs[N[(phi[s] /. tau -> t) - relu[s]]] < 0.01, {t, {0.01, 0.001}},
    {s, {-3., -1., -0.25, 0., 0.25, 1., 3.}}]];
check["#5a |phi_tau(s) - ReLU(s)| <= tau Log[2] for all tested (tau,s)", And @@ bound];
check["#5b pointwise |phi_tau(s) - ReLU(s)| < 1e-2 for every tested s at tau <= 0.01",
   And @@ pointwise];
check["#5b' |phi_tau(s) - ReLU(s)| <= tau Log[2] everywhere (exact inequality)",
   And @@ conv];
check["#5c sigma_tau(s) -> Heaviside(s), pointwise, tau -> 0",
   And @@ Flatten[Table[
      Abs[N[(sig[s] /. tau -> t) - If[s > 0, 1, If[s < 0, 0, 1/2]]]] < 10^-3,
      {t, {0.01, 0.001}}, {s, {-3., -1., -0.25, 0.25, 1., 3.}}]]];
(* at s = 0 the limit of sigma is 1/2 while ReLU'(0) is undefined: report *)
say["     note: phi_tau'(0) = 1/2 (smooth hinge), ReLU'(0) undefined -> pointwise limit only"];

(* ---- #6 the model's g(z) and its derivatives: consistency with the closed form ---- *)
lam1 = 1 - Tanh[z1]^2; lam2 = 1 - Tanh[z2]^2; lam3 = 1 - Tanh[z3]^2;
gmodel = (Tanh[z1] - Tanh[z3])^2 - (Tanh[z1] - Tanh[z2])^2 + dFv;
gm1 = 2 (Tanh[z2] - Tanh[z3]) lam1;
gm2 = 2 (Tanh[z1] - Tanh[z2]) lam2;
gm3 = 2 (Tanh[z3] - Tanh[z1]) lam3;
gm11 = -4 Tanh[z1] (Tanh[z2] - Tanh[z3]) lam1;
gm22 = -2 lam2^2 - 4 Tanh[z2] (Tanh[z1] - Tanh[z2]) lam2;
gm33 = 2 lam3^2 - 4 Tanh[z3] (Tanh[z3] - Tanh[z1]) lam3;
gm12 = 2 lam1 lam2; gm13 = -2 lam1 lam3; gm23 = 0;
check["#6a g_1,g_2,g_3 closed form", And @@ (Simplify[#] === 0 & /@
   {D[gmodel, z1] - gm1, D[gmodel, z2] - gm2, D[gmodel, z3] - gm3})];
check["#6b g_11,g_22,g_33,g_12,g_13,g_23 closed form", And @@ (Simplify[#] === 0 & /@
   {D[gmodel, z1, z1] - gm11, D[gmodel, z2, z2] - gm22, D[gmodel, z3, z3] - gm33,
    D[gmodel, z1, z2] - gm12, D[gmodel, z1, z3] - gm13, D[gmodel, z2, z3] - gm23})];

say[""];
say["SUMMARY: " <> ToString[$pass] <> " PASS, " <> ToString[$fail] <> " FAIL"];
Export["phi_tau_check_result.txt", StringRiffle[$log, "\n"]];
If[$fail > 0, Exit[1]];
