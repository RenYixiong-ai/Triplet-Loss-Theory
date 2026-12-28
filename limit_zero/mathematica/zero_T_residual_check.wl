(* zero_T_residual_check.wl — MMA-side residual of the zero-T tau map at the
   Python-provided GH-v fixed points (see zero_T_numerical_check.wl). *)
ClearAll["Global`*"];
gFun[z_List, dF_] := (Tanh[z[[1]]] - Tanh[z[[3]]])^2 -
   (Tanh[z[[1]]] - Tanh[z[[2]]])^2 + dF;
gradG[z_List] := Module[{t1, t2, t3, s1, s2, s3},
   t1 = Tanh[z[[1]]]; t2 = Tanh[z[[2]]]; t3 = Tanh[z[[3]]];
   s1 = 1 - t1^2; s2 = 1 - t2^2; s3 = 1 - t3^2;
   {2 s1 (t2 - t3), 2 s2 (t1 - t2), 2 s3 (t3 - t1)}];
sigmoidTau[g_, tau_] := 1/(1 + Exp[-g/tau]);
softplusTau[g_, tau_] := tau*Log[1 + Exp[g/tau]];
hessG[z_List] := Module[{t1, t2, t3, s1, s2, s3},
   t1 = Tanh[z[[1]]]; t2 = Tanh[z[[2]]]; t3 = Tanh[z[[3]]];
   s1 = 1 - t1^2; s2 = 1 - t2^2; s3 = 1 - t3^2;
   {{-4 t1 (t2 - t3) s1, 2 s1 s2, -2 s1 s3},
    {2 s1 s2, -2 s2^2 - 4 t2 (t1 - t2) s2, 0},
    {-2 s1 s3, 0, 2 s3^2 - 4 t3 (t3 - t1) s3}}];
tauEnvelope[zbar_List, dF_, c_, tau_] := Module[{u, z, g, lam, gr, Hg,
   psiGrad, psiHess, du, psi, best, cand},
  best = {Infinity, {0, 0, 0}};
  Do[u = cand;
   Do[z = zbar + u; g = gFun[z, dF]; lam = sigmoidTau[g, tau];
    gr = gradG[z]; Hg = hessG[z];
    psiGrad = lam*gr + u/c;
    psiHess = lam*Hg + (lam (1 - lam)/tau)*Outer[Times, gr, gr] +
      IdentityMatrix[3]/c;
    du = -LinearSolve[psiHess, psiGrad]; u = u + 0.8*du;
    If[Norm[du] < 1*^-10 (1 + Norm[u]), Break[]], {25}];
   z = zbar + u; psi = softplusTau[gFun[z, dF], tau] + Norm[u]^2/(2 c);
   If[psi < best[[1]], best = {psi, u, z}], {cand, {{0, 0, 0}}}];
  {best[[1]], best[[2]], best[[3]]}];
ghNodes[n_] := Module[{mat, ev, vecs},
  mat = SparseArray[{Band[{1, 1}] -> 0.0,
     Band[{1, 2}] -> Sqrt[Range[n - 1]/2.0],
     Band[{2, 1}] -> Sqrt[Range[n - 1]/2.0]}, {n, n}];
  {ev, vecs} = Eigensystem[N[mat, 40]];
  {Sqrt[2]*ev, (vecs[[All, 1]])^2}];
ghNodes3[n_] := Module[{xs, ws, grid, wgrid},
  {xs, ws} = ghNodes[n];
  grid = Flatten[Table[{xs[[i]], xs[[j]], xs[[k]]}, {i, n}, {j, n}, {k, n}], 2];
  wgrid = Flatten[Table[ws[[i]]*ws[[j]]*ws[[k]], {i, n}, {j, n}, {k, n}], 2];
  {grid, wgrid}];
zeroTMap[{M_, q_, chi_}, Delta_, alpha_, dF_] :=
  Module[{c = Delta^2*chi, sq = Sqrt[Max[q, 1*^-12]], y = {1, -1, 1},
    termM, termQ, termChi},
   termM = 0; termQ = 0; termChi = 0;
   Do[zbar = 1.0*y*M + Delta*sq*pair[[1]];
    env = tauEnvelope[zbar, dF, c, 0.25];
    g = gFun[env[[3]], dF];
    ghat = sigmoidTau[g, 0.25]*gradG[env[[3]]];
    termM += pair[[2]]*(ghat[[1]] + ghat[[3]] - ghat[[2]]);
    termQ += pair[[2]]*(pair[[1]] . ghat);
    termChi += pair[[2]]*(Norm[env[[2]]]^2),
    {pair, Transpose[{nodes, wts}]}];
   {-alpha*1.0*chi*termM, 1/(0.8 + (alpha*Delta/sq)*termQ),
    (-alpha*1.0*chi*termM)^2 + (alpha/Delta^2)*termChi}];

{nodes, wts} = ghNodes3[7];
cases = {1 -> {0.6, 0.7, 1.3}, 2 -> {1.0, 0.5, 2.1}, 3 -> {0.4, 1.2, 1.7}};
pyFile = FileNameJoin[{DirectoryName[$InputFileName], "py_gh_fixedpts.csv"}];
pyRows = Import[pyFile, "CSV"];
resRows = {};
Do[
  {ci, Mp, qp, chip} = ToExpression /@ pyRows[[ri]];
  {Delta, alpha, dF} = Lookup[cases, ToExpression[ci]];
  F = zeroTMap[{Mp, qp, chip}, Delta, alpha, dF];
  res = Norm[F - {Mp, qp, chip}]/Max[Norm[{Mp, qp, chip}], 1*^-10];
  AppendTo[resRows, {ci, N[res, 20]}];
  Print["py fixed point case ", ci, " residual (MMA map) = ", N[res, 12]],
  {ri, 2, Length[pyRows]}];
Export[FileNameJoin[{DirectoryName[$InputFileName], "mma_residuals.csv"}],
  Prepend[resRows, {"case", "residual"}], "CSV"];
Print["wrote mma_residuals.csv"];
