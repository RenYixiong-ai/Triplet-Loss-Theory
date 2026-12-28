(* M0_stability_check.wl -- symbolic/numeric checks of the M=0 linear-stability
   derivation (E3 / R1-M2 a1).  Run: wolframscript -file M0_stability_check.wl
   Each check prints PASS/FAIL; exit code 0 only if all pass. *)

ClearAll["Global`*"];
results = {};

(* ------------------------------------------------------------------ *)
(* 1. w -> -w symmetry: g is even in z, so the energy depends on M only
      through M^2 (foundation of the M=0 fixed point). *)
g[z1_, z2_, z3_, dF_] := (Tanh[z1] - Tanh[z3])^2 - (Tanh[z1] - Tanh[z2])^2 + dF;
evenSym = Simplify[g[-z1, -z2, -z3, dF] == g[z1, z2, z3, dF]];
AppendTo[results, {"g_even_symmetry", evenSym}];
Print["1. g(-z)==g(z) : ", If[TrueQ[evenSym], "PASS", "FAIL"]];

(* ------------------------------------------------------------------ *)
(* 2. Envelope theorem: ell*(zbar) = psi(zbar, u*), u* stationarity
      F_u = 0  =>  d ell*/d zbar = d psi/d zbar  (the u* term vanishes).
      With psi = phi(g(zbar+u)) + |u|^2/(2c), d psi/d zbar = lam grad g(z*)
      =: ghat.  (Symbolic in the ABSTRACT variables: just the identity
      d(phi(g(z+u)))/dzbar = lam grad g(z+u).) *)
lam = 1/(1 + Exp[-g[zz1, zz2, zz3, dF]/tau]);
phi = tau Log[1 + Exp[g[zz1, zz2, zz3, dF]/tau]];
gradg = {D[g[zz1, zz2, zz3, dF], zz1],
         D[g[zz1, zz2, zz3, dF], zz2],
         D[g[zz1, zz2, zz3, dF], zz3]};
envThm = And @@ Table[
  Simplify[D[phi, {zz1, zz2, zz3}[[i]]] == lam * gradg[[i]]],
  {i, 1, 3}];
AppendTo[results, {"envelope_theorem_grad", envThm}];
Print["2. envelope theorem grad : ", If[TrueQ[envThm], "PASS", "FAIL"]];

(* ------------------------------------------------------------------ *)
(* 3. Envelope Hessian = Schur complement (numeric, generic symmetric h').
      H_env = h' - h'.(h' + I/c)^-1.h'  =  h'.(I + c h')^-1. *)
SeedRandom[0];
hp = RandomReal[{-1, 1}, {3, 3}]; hp = (hp + Transpose[hp])/2;
c = 0.5;
Huu = hp + IdentityMatrix[3]/c;
Henv1 = hp - hp . Inverse[Huu] . hp;
Henv2 = hp . Inverse[IdentityMatrix[3] + c hp];
schurCheck = Max[Abs[Henv1 - Henv2]] < 10^-10;
AppendTo[results, {"schur_complement_forms", schurCheck}];
Print["3. Schur complement equivalence : ", If[schurCheck, "PASS", "FAIL"]];

(* ------------------------------------------------------------------ *)
(* 4. Stability relation: F_M = M - chi dE0/dM  =>  lambda_align = dF_M/dM
      = 1 - chi E0''(0), so lambda_align = 1 <==> E0''(0) = 0. *)
E0 = E0ofM[M, chi];  (* abstract E0(M) *)
FM = M - chi * D[E0, M];
rel = Simplify[D[FM, M] == 1 - chi * D[E0, {M, 2}]];
relCheck = TrueQ[rel];
AppendTo[results, {"lambda_align_E0_curvature", relCheck}];
Print["4. lambda_align = 1 - chi E0''(0) : ", If[relCheck, "PASS", "FAIL"]];

(* ------------------------------------------------------------------ *)
(* summary *)
allPass = And @@ (Last /@ results);
Print["-----------------------------------"];
Print[If[allPass, "ALL PASS", "SOME FAIL"]];
Quit[If[allPass, 0, 1]];
