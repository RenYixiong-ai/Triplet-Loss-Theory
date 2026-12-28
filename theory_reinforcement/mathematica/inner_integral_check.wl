(* ::Package:: *)
(* inner_integral_check.wl -- matched Gauss-Hermite inner integral vs NIntegrate. *)
$log = {};
say[s_] := (AppendTo[$log, s]; WriteString[OutputStream["stdout", 1], s, "\n"]);
$pass = 0; $fail = 0;
check[name_, cond_] := Module[{c = TrueQ[cond]},
   If[c, $pass++, $fail++];
   say[StringJoin["[", If[c, "PASS", "FAIL"], "] ", name]]];
$dir = DirectoryName[$InputFileName]; If[$dir === "", $dir = "."];
say["=== inner_integral_check.wl ==="];
say["date: " <> DateString[]];

ghRuleGL[n_] := Module[{jac, ev, V},
   jac = SparseArray[{{i_, i_} -> 0., {i_, j_} /; Abs[i - j] == 1 -> Sqrt[Min[i, j]/2]},
     {n, n}];
   {ev, V} = Eigensystem[N[jac]];
   {Sqrt[2] ev, V[[1]]^2}];

draws = Import[FileNameJoin[{$dir, "..", "data", "crosscheck_inner.json"}], "RawJSON"];
If[! ListQ[draws], draws = {draws}];
worstGH = 0.; worstPy = 0.;

Do[
  Module[{d, tau, beta, dFv, m0, phi, gm, Hmod, psi, zb, chi, alpha, sols, wst,
    Gk, L, Ingh, Ini, relGH, nd, wt, xg, pts, logw, wgt, hs, gs1, sig, ag, sH2,
    py, pyS, relPy},
   d = draws[[i]];
   tau = d["tau"]; beta = d["beta"]; dFv = d["dF"]; m0 = d["m"];
   phi[s_] := tau Log[1 + Exp[s/tau]];
   gm[z1_, z2_, z3_] := (Tanh[z1] - Tanh[z3])^2 - (Tanh[z1] - Tanh[z2])^2 + dFv;
   Hmod[z1_, z2_, z3_] := phi[gm[z1, z2, z3]];
   zb = d["zbar"]; chi = d["chi"]; alpha = d["alpha"];
   psi[w1_, w2_, w3_] := beta Hmod[zb[[1]] + w1, zb[[2]] + w2, zb[[3]] + w3]
      + (w1^2 + w2^2 + w3^2)/(2 chi);
   sols = SortBy[Flatten[Table[
       FindMinimum[psi[w1, w2, w3], {{w1, a}, {w2, 0.}, {w3, c}}, MaxIterations -> 120],
       {a, {-1., 0., 1.}}, {c, {-1., 0., 1.}}], 2], First];
   wst = {w1, w2, w3} /. Last[First[sols]];
   Gk = Table[D[psi[w1, w2, w3], wi, wj], {wi, {w1, w2, w3}}, {wj, {w1, w2, w3}}]
      /. Thread[{w1, w2, w3} -> wst];
   L = CholeskyDecomposition[Inverse[Gk]];
   Ini = NIntegrate[
     Exp[-psi[wst[[1]] + (L.{x1, x2, x3})[[1]], wst[[2]] + (L.{x1, x2, x3})[[2]],
           wst[[3]] + (L.{x1, x2, x3})[[3]]] + (x1^2 + x2^2 + x3^2)/2],
     {x1, -6, 6}, {x2, -6, 6}, {x3, -6, 6},
     Method -> "GlobalAdaptive", PrecisionGoal -> 5, MaxRecursion -> 9];
   Do[
    {nd, wt} = ghRuleGL[nu];
    xg = Flatten[Table[{a, b, c}, {a, nd}, {b, nd}, {c, nd}], 1];
    pts = Table[wst + L.xg[[k]], {k, Length[xg]}];
    logw = Table[-psi[pts[[k, 1]], pts[[k, 2]], pts[[k, 3]]]
        + 0.5 (xg[[k]].xg[[k]]), {k, Length[xg]}];
    logw = logw - Max[logw];
    wgt = Exp[logw] Flatten[Table[wa wb wc, {wa, wt}, {wb, wt}, {wc, wt}]];
    Ingh = Total[wgt];
    relGH = Abs[Ingh - Ini]/Abs[Ini];
    If[relGH > worstGH, worstGH = relGH];
    say["   draw " <> ToString[i] <> " nu=" <> ToString[nu] <> " : GH = "
      <> ToString[ScientificForm[Ingh, 6]] <> " , NIntegrate = "
      <> ToString[ScientificForm[Ini, 6]] <> " , rel = "
      <> ToString[ScientificForm[relGH, 3]]];
    If[nu == 12,
      hs = Hmod @@@ pts;
      gs1 = Table[(D[gm[a1, a2, a3], ai] /. {a1 -> p[[1]], a2 -> p[[2]], a3 -> p[[3]]}),
        {p, pts}, {ai, {a1, a2, a3}}];
      sig = 1/(1 + Exp[-hs/tau]);
      ag = Table[Total[wgt sig gs1[[All, k]]]/Ingh, {k, 3}];
      sH2 = Total[ag^2];
      py = d["stats_nu12"];
      pyS = -py["Qh"]/(alpha d["beta"]^2 d["delta"]^2);
      relPy = Abs[sH2 - pyS]/(Abs[pyS] + 10^-30);
      If[relPy > worstPy, worstPy = relPy];
      say["        nu=12 sum_i <H_i>^2 : mathematica " <> ToString[sH2]
        <> " , python " <> ToString[pyS] <> " , rel = "
        <> ToString[ScientificForm[relPy, 3]]];
      ];
    , {nu, {4, 8, 12}}];
   ], {i, Min[3, Length[draws]]}];

check["(A1) matched Gauss-Hermite vs NIntegrate: worst rel err < 5e-3", worstGH < 5 10^-3];
check["(A2) matched GH (nu=12) vs python solver: worst rel err < 1e-2", worstPy < 10^-2];
say["   worst GH-vs-NIntegrate rel err = " <> ToString[ScientificForm[worstGH, 3]]];
say["   worst python rel err            = " <> ToString[ScientificForm[worstPy, 3]]];
say[""];
say["SUMMARY: " <> ToString[$pass] <> " PASS, " <> ToString[$fail] <> " FAIL"];
Export[FileNameJoin[{$dir, "inner_integral_check_result.txt"}], StringRiffle[$log, "\n"]];
If[$fail > 0, Exit[1]];
