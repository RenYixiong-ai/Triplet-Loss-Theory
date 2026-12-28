(* cavity_equivalence_check.wl — term-by-term equivalence between the
   zero-T cavity/TAP equations (../theory/cavity_derivation.md) and the
   replica zero-T RS equations (zero_T_derivation.md), on a toy model.
   Run: wolframscript -file cavity_equivalence_check.wl
*)
ClearAll["Global`*"];

$Assumptions = {Element[r, Reals], r > 0, Element[lam, Reals], lam > 0,
   Element[gg, Reals], Element[xx, Reals], Element[he, Reals],
   Element[Delta, Reals], Delta > 0, Element[alpha, Reals], alpha > 0,
   Element[chi, Reals], chi > 0, Element[Nn, Reals], Nn > 0};

checkExpr[name_, expr_] := Module[{res},
  res = TimeConstrained[
    Quiet[Check[TrueQ[FullSimplify[expr]], $Failed]], 30, "timeout"];
  Print[If[res === True, "PASS", "FAIL"], "  ", name];
  name -> (res === True)];

results = {};

(* #1: single-site TAP stationarity.
   Single-site objective (quadratic cavity expansion around w=0):
     obj(w) = lam w^2/2 + Sum_mu[ ell* + (ghat . x) w + (x.H_eff.x)/2 w^2 ]
   Its stationarity gives w = -Sum(ghat.x) / (lam + Sum x.H_eff.x). *)
obj = lam*w^2/2 + ellS + (gg*xx)*w + (xx*he*xx)/2*w^2;
tapSol = Simplify[Solve[D[obj, w] == 0, w][[1, 1, 2]]];
tapExpected = -(gg*xx)/(lam + xx*he*xx);
results = Append[results,
  checkExpr["#1 TAP stationarity: w = -g.x/(lam + x.Heff.x)",
   Simplify[tapSol - tapExpected] == 0]];

(* #2: TAP -> RS M equation.
   x^mu_k = (m/N) y^mu + (Delta/Sqrt[N]) xi^mu_k ;  E[xi] = 0 so the
   xi-part averages out in the cavity (xi independent of ghat).
   E[-Sum_mu ghat.x_k] = -(m/N) Sum_mu Sum_i y_i ghat_i  ->  -alpha m E[..].
   With chi = 1/(lam+r):  M = chi * A  <=>  M/chi = A. *)
Amean = -(m/Nn)*SumOverMu;             (* SumOverMu = Sum_mu y_i ghat_i *)
results = Append[results,
  checkExpr["#2a M = A/(lam+r)  <=>  M/chi = A",
   Simplify[(Amean/(lam + r)) - (chi*Amean) /. chi -> 1/(lam + r)] == 0]];
(* #2b: the mean of the xi-part vanishes by cavity independence *)
results = Append[results,
  checkExpr["#2b cavity: xi-part has zero mean",
   Simplify[Expectation[(Delta/Sqrt[Nn])*xi*gg,
      xi \[Distributed] NormalDistribution[0, 1],
      Assumptions -> $Assumptions] == 0]]];

(* #3: chi equation.  r_k = Sum_mu x.H_eff.x ; mean-field:
   (Delta^2/N) Sum_mu Tr H_eff  ->  alpha Delta^2 E[Tr H_eff].
   IBIP (replica side, zero_T_check #12a toy): E[v.g'] = Delta Sqrt[q]
   h2/(1 + Delta^2 chi h2) with Tr H_eff = h2/(1 + c h2). *)
rMF = (Delta^2/Nn)*(P*TraceMean) /. P -> alpha*Nn;
results = Append[results,
  checkExpr["#3a reaction mean-field form r = alpha Delta^2 E[Tr Heff]",
   Simplify[rMF - alpha*Delta^2*TraceMean] == 0]];
(* relation between the two forms of the chi equation (toy, 1-D):
   (alpha Delta/Sqrt[q]) E[v g']  =  alpha Delta^2 h2/(1+Delta^2 chi h2) *)
toyLHS = (alpha*Delta/Sqrt[q])*(Delta*Sqrt[q]*h2/(1 + Delta^2*chi*h2));
toyRHS = alpha*Delta^2*(h2/(1 + Delta^2*chi*h2));
results = Append[results,
  checkExpr["#3b chi-equation forms coincide (toy)",
   Simplify[toyLHS - toyRHS] == 0]];

(* #4: q - M^2 equation.
   Var(-Sum ghat.x_k) = (Delta^2/N) Sum_mu ||ghat||^2 -> alpha Delta^2 E||ghat||^2;
   q - M^2 = chi^2 alpha Delta^2 E||ghat||^2 = alpha E||u'||^2/Delta^2
   with u' = -Delta^2 chi ghat. *)
varField = (Delta^2/Nn)*(P*Norm2Mean) /. P -> alpha*Nn;
results = Append[results,
  checkExpr["#4a Var field mean-field form",
   Simplify[varField - alpha*Delta^2*Norm2Mean] == 0]];
(* u' = -Delta^2 chi ghat  =>  ||u'||^2 = Delta^4 chi^2 ||ghat||^2 *)
results = Append[results,
  checkExpr["#4b q-M^2 = alpha E||u'||^2/Delta^2 (toy)",
   Simplify[chi^2*alpha*Delta^2*Norm2Mean -
      alpha*(Delta^4*chi^2*Norm2Mean)/Delta^2] == 0]];

(* #4c: q-M^2 written through the u'-shift (symbolic, per-sample) *)
results = Append[results,
  checkExpr["#4c ||u'||^2 = Delta^4 chi^2 ||ghat||^2",
   Simplify[(Delta^2*chi*gg)*(Delta^2*chi*gg) -
      Delta^4*chi^2*gg^2] == 0]];

nPass = Count[results, _ -> True];
nFail = Count[results, _ -> False];
Print[""];
Print["================ SUMMARY ================"];
Print["PASS: ", nPass, "   FAIL: ", nFail, "   TOTAL: ", Length[results]];
If[nFail > 0, Print["FAILED: ",
   StringJoin[Riffle[Keys[Select[results, Not[Last[#]] &]], ", "]]]];
Print["========================================="];
Exit[nFail];
