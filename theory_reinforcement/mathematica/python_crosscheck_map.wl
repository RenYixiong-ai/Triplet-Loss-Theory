(* ::Package:: *)
(* python_crosscheck_map.wl -- Mathematica <-> python cross-validation of the RS
   map assembly and of the fixed point (AGENTS.md section 2.4), using the
   per-v-node data in data/crosscheck_map.json (no NIntegrate, so it runs fast).

   (B) Mathematica recomputes <H_i>, <H_i H_j>, <H_ij> at the same nodes with its
       own pure-function implementation, assembles Mh, qh, Qh, A, K_AT and
       compares with the python values (target < 1e-4);
   (C) the entropy-sector relations and the fixed-point residual of the python
       saddle point (target < 1e-4).

   Run: wolframscript -file python_crosscheck_map.wl
*)
$log = {};
say[s_] := (AppendTo[$log, s]; WriteString[OutputStream["stdout", 1], s, "\n"]);
$dir = DirectoryName[$InputFileName];
If[$dir === "", $dir = "."];
export[] := Export[FileNameJoin[{$dir, "python_crosscheck_map_result.txt"}],
   StringRiffle[$log, "\n"]];
$pass = 0; $fail = 0;
check[name_, cond_] := Module[{c = TrueQ[cond]},
   If[c, $pass++, $fail++];
   say[StringJoin["[", If[c, "PASS", "FAIL"], "] ", name]]];

say["=== python_crosscheck_map.wl ==="];
say["date: " <> DateString[]];

ghRuleGL[n_] := Module[{jac, ev, V},
   jac = SparseArray[{{i_, i_} -> 0., {i_, j_} /; Abs[i - j] == 1 -> Sqrt[Min[i, j]/2]},
     {n, n}];
   {ev, V} = Eigensystem[N[jac]];
   {Sqrt[2] ev, V[[1]]^2}];

maps = Import[FileNameJoin[{$dir, "..", "data", "crosscheck_map.json"}], "RawJSON"];
If[! ListQ[maps], maps = {maps}];
say["records: " <> ToString[Length[maps]]];

worstMap = 0.; worstFixed = 0.;

runPoint[rec_] := Module[
  {pr, tau, beta, dFv, m0, alpha, delta, lam, Mv, qv, Qv, gf, Hf, sgf, dg, d2g,
   Hgrad, Hhess, nd, wt, nv, wv0, sumM, sumTherm, sumQ, sumK, MhM, qhM, QhM,
   AM, KATM, mapPy, st, mh, qh0, Qh0, AA, Mnew, Qnew, qnew, fixedRes, rep},
  pr = rec["params"];
  tau = pr["tau"]; beta = pr["beta"]; dFv = pr["dF"]; m0 = pr["m"];
  alpha = pr["alpha"]; delta = pr["delta"]; lam = pr["lam"];
  Mv = pr["M"]; qv = pr["q"]; Qv = pr["Q"];
  (* independent pure-function implementation (Function has HoldAll, so the
     Table iterators are injected with With) *)
  gf = Function[{z1, z2, z3}, (Tanh[z1] - Tanh[z3])^2 - (Tanh[z1] - Tanh[z2])^2 + dFv];
  Hf = Function[{z1, z2, z3}, tau Log[1 + Exp[gf[z1, z2, z3]/tau]]];
  sgf = Function[{z1, z2, z3}, 1/(1 + Exp[-gf[z1, z2, z3]/tau])];
  dg = Table[With[{ii = ai},
      Function[{z1, z2, z3}, Evaluate[D[gf[a1, a2, a3], ii]] /.
        {a1 -> z1, a2 -> z2, a3 -> z3}]], {ai, {a1, a2, a3}}];
  d2g = Table[With[{ii = ai, jj = aj},
      Function[{z1, z2, z3}, Evaluate[D[gf[a1, a2, a3], ii, jj]] /.
        {a1 -> z1, a2 -> z2, a3 -> z3}]], {ai, {a1, a2, a3}}, {aj, {a1, a2, a3}}];
  Hgrad = Table[With[{k0 = k},
      Function[{z1, z2, z3}, sgf[z1, z2, z3] dg[[k0]][z1, z2, z3]]], {k, 3}];
  Hhess = Table[With[{k0 = k, l0 = l},
      Function[{z1, z2, z3},
       sgf[z1, z2, z3] d2g[[k0, l0]][z1, z2, z3]
       + sgf[z1, z2, z3] (1 - sgf[z1, z2, z3])/tau
         dg[[k0]][z1, z2, z3] dg[[l0]][z1, z2, z3]]], {k, 3}, {l, 3}];
  {nd, wt} = ghRuleGL[rec["n_u"]];
  nv = Length[rec["nodes"]];
  wv0 = rec["v_weights"];
  sumM = 0.; sumTherm = 0.; sumQ = 0.; sumK = 0.;
  Do[
   Module[{nd0, zb, chi, wst, L, xg, pts, wvec, z1, z2, z3, logw, wgt, nrm,
     ag, ao, ah, Cm, tr, termQ, termM, hgv, hhv},
    nd0 = rec["nodes"][[k]];
    zb = nd0["zbar"]; chi = nd0["chi"]; wst = nd0["wstar"]; L = nd0["L"];
    xg = Flatten[Table[{a, b, c}, {a, nd}, {b, nd}, {c, nd}], 2];
    pts = Table[zb + wst + L.xg[[m]], {m, Length[xg]}];
    z1 = pts[[All, 1]]; z2 = pts[[All, 2]]; z3 = pts[[All, 3]];
    wvec = pts - ConstantArray[zb, Length[pts]];
    logw = -beta Hf[z1, z2, z3]
       - (1/(2 chi)) (wvec[[All, 1]]^2 + wvec[[All, 2]]^2 + wvec[[All, 3]]^2)
       + 0.5 (xg[[All, 1]]^2 + xg[[All, 2]]^2 + xg[[All, 3]]^2);
    logw = logw - Max[logw];
    wgt = Exp[logw] Flatten[Table[wa wb wc, {wa, wt}, {wb, wt}, {wc, wt}]];
    nrm = Total[wgt];
    hgv = Table[Hgrad[[j]][z1, z2, z3], {j, 3}];
    hhv = Table[Hhess[[j, l]][z1, z2, z3], {j, 3}, {l, 3}];
    ag = Table[Total[wgt hgv[[j]]]/nrm, {j, 3}];
    ao = Table[Total[wgt hgv[[j]] hgv[[l]]]/nrm, {j, 3}, {l, 3}];
    ah = Table[Total[wgt hhv[[j, l]]]/nrm, {j, 3}, {l, 3}];
    Cm = Table[beta^2 (ao[[j, l]] - ag[[j]] ag[[l]]) - beta ah[[j, l]], {j, 3}, {l, 3}];
    termM = ag[[1]] + ag[[3]] - ag[[2]];
    tr = Sum[ah[[j, j]] - beta ao[[j, j]], {j, 3}];
    termQ = Sum[ag[[j]]^2, {j, 3}];
    sumM += wv0[[k]] termM; sumTherm += wv0[[k]] tr; sumQ += wv0[[k]] termQ;
    sumK += wv0[[k]] Total[Cm Cm, 2];
    ], {k, nv}];
  MhM = -alpha beta m0 sumM;
  qhM = alpha beta delta^2 sumTherm/2;
  QhM = -alpha beta^2 delta^2 sumQ;
  AM = 2 qhM - QhM + beta lam;
  KATM = sumK;
  mapPy = rec["map_small"];
  rep = Max[
    Abs[MhM - mapPy["Mh"]]/(Abs[mapPy["Mh"]] + 10^-30),
    Abs[qhM - mapPy["qh"]]/(Abs[mapPy["qh"]] + 10^-30),
    Abs[QhM - mapPy["Qh"]]/(Abs[mapPy["Qh"]] + 10^-30),
    Abs[KATM - mapPy["KAT"]]/(Abs[mapPy["KAT"]] + 10^-30)];
  say["   map(nv=" <> ToString[rec["n_v"]] <> ", nu=" <> ToString[rec["n_u"]]
    <> "): Mh " <> ToString[NumberForm[MhM, 10]] <> " vs "
    <> ToString[NumberForm[mapPy["Mh"], 10]]
    <> " ; qh " <> ToString[NumberForm[qhM, 8]] <> " vs "
    <> ToString[NumberForm[mapPy["qh"], 8]]
    <> " ; Qh " <> ToString[NumberForm[QhM, 8]] <> " vs "
    <> ToString[NumberForm[mapPy["Qh"], 8]]
    <> " ; K_AT " <> ToString[NumberForm[KATM, 10]] <> " vs "
    <> ToString[NumberForm[mapPy["KAT"], 10]]];
  st = rec["map_high"];
  mh = st["Mh"]; qh0 = st["qh"]; Qh0 = st["Qh"];
  AA = 2 qh0 - Qh0 + beta lam;
  Mnew = mh/AA; Qnew = (mh^2 - Qh0)/AA^2; qnew = 1/AA + Qnew;
  fixedRes = Max[Abs[Mnew - Mv]/(1 + Abs[Mv]), Abs[qnew - qv]/(1 + Abs[qv]),
    Abs[Qnew - Qv]/(1 + Abs[Qv])];
  say["   fixed-point residual (high-accuracy map) = "
    <> ToString[ScientificForm[fixedRes, 3]] <> " ; A = " <> ToString[AA]
    <> " , 1/(q-Q) = " <> ToString[1/(qv - Qv)]];
  {rep, fixedRes}];

Do[
  Module[{r},
   r = runPoint[maps[[i]]];
   worstMap = Max[worstMap, r[[1]]];
   worstFixed = Max[worstFixed, r[[2]]];
   check["(point " <> ToString[i] <> ") RS map assembly vs python < 1e-4",
     r[[1]] < 10^-4];
   check["(point " <> ToString[i] <> ") fixed-point residual < 1e-4",
     r[[2]] < 10^-4];
   export[];
   ], {i, Length[maps]}];

say["   worst map relative error = " <> ToString[ScientificForm[worstMap, 3]]];
say["   worst fixed-point resid  = " <> ToString[ScientificForm[worstFixed, 3]]];
say[""];
say["SUMMARY: " <> ToString[$pass] <> " PASS, " <> ToString[$fail] <> " FAIL"];
export[];
If[$fail > 0, Exit[1]];
