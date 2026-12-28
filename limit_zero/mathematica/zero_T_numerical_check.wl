(* zero_T_numerical_check.wl — Mathematica side of the numerical
   cross-validation vs the Python solver (AGENTS.md rule 2.4, revision
   14.4 three-point protocol).

   Driver order (see ../code/compare_numerical_check.py docstring):
     1. python3 compare_numerical_check.py --prep     -> mma_input.csv
     2. this script                                    -> zero_T_numerical_check_out.csv
     3. python3 compare_numerical_check.py             -> final verdict + exit code

   Three genuinely different parameter/field points:
     case i: (Delta, alpha, dF) = (0.6,0.7,1.3), (1.0,0.5,2.1), (0.4,1.2,1.7),
             lam = 0.8, tau = 0.25, beta = 20, c0 = 0.55,
             zbar_i = three DIFFERENT random field points (SeedRandom[7]).

   Checks performed here (every one guarded by NumericQ/TrueQ, all enter
   the exit code):
     integral   : adaptive 3-D NIntegrate with an explicit error estimate
                  (IntegrationMonitor); the estimate is written to the CSV
                  and must be bounded (Python enforces the bound).
     envelope   : multi-start FindMinimum on the smooth tau-problem at the
                  field points (independent of Python's Newton).
     mirror map : the SHARED deterministic mirror map (13 fixed starts,
                  damped Newton with the same backtracking/LM-fallback,
                  same acceptance and best-selection rules as
                  compare_numerical_check.py) evaluated at the fixed test
                  points and at the Python fixed points (read from
                  mma_input.csv).  Failed nodes are masked with their
                  weights and the weights renormalized; n_fail is reported.
     residual   : ||map(x_py) - x_py|| / max(||x_py||, 1e-10) at the Python
                  fixed point (mmaMapResidualAtPy) — the MMA-side equation
                  residual, compared against the Python-side residual.

   Meta-test (revision 14.4): a deliberately BROKEN map (flipped sign on the
   M-term) must NOT reproduce the correct map at case 1's test point; if it
   does, the verification framework itself is broken and the script exits 1.
*)
ClearAll["Global`*"];
SeedRandom[7];

(* ---- analytic helpers (identical formulas to zero_T_core.py) ---- *)
gFun[z_List, dF_] := (Tanh[z[[1]]] - Tanh[z[[3]]])^2 -
   (Tanh[z[[1]]] - Tanh[z[[2]]])^2 + dF;
gradG[z_List] := Module[{t1, t2, t3, s1, s2, s3},
   t1 = Tanh[z[[1]]]; t2 = Tanh[z[[2]]]; t3 = Tanh[z[[3]]];
   s1 = 1 - t1^2; s2 = 1 - t2^2; s3 = 1 - t3^2;
   {2 s1 (t2 - t3), 2 s2 (t1 - t2), 2 s3 (t3 - t1)}];
hessG[z_List] := Module[{t1, t2, t3, s1, s2, s3},
   t1 = Tanh[z[[1]]]; t2 = Tanh[z[[2]]]; t3 = Tanh[z[[3]]];
   s1 = 1 - t1^2; s2 = 1 - t2^2; s3 = 1 - t3^2;
   {{-4 t1 (t2 - t3) s1, 2 s1 s2, -2 s1 s3},
    {2 s1 s2, -2 s2^2 - 4 t2 (t1 - t2) s2, 0},
    {-2 s1 s3, 0, 2 s3^2 - 4 t3 (t3 - t1) s3}}];
sigmoidTau[g_, tau_] := 1/(1 + Exp[-g/tau]);
softplusTau[g_, tau_] := If[g > 0, g + tau*Log[1 + Exp[-g/tau]],
   tau*Log[1 + Exp[g/tau]]];

(* tau-envelope via multi-start FindMinimum (independent of the Python
   damped-Newton implementation; used ONLY at the three field points) *)
tauEnvelope[zbar_List, dF_, c_, tau_] := Module[{obj, cand, r, best, uu},
  obj[{x_, y_, z_}] :=
    softplusTau[gFun[zbar + {x, y, z}, dF], tau] +
    (x^2 + y^2 + z^2)/(2 c);
  best = {Infinity, {0, 0, 0}};
  Do[
   r = Quiet[FindMinimum[obj[{x, y, z}], {{x, cand[[1]]},
      {y, cand[[2]]}, {z, cand[[3]]}}, WorkingPrecision -> 20,
     PrecisionGoal -> 12, AccuracyGoal -> 12]];
   If[NumericQ[r[[1]]] && r[[1]] < best[[1]],
    uu = {x, y, z} /. r[[2]];
    best = {r[[1]], uu}],
   {cand, Join[{{0, 0, 0}}, -#*gradG[zbar] & /@ {c, 1.0},
     {{1, -1, 1}, {-1, 1, -1}, {0.5, 0.5, -0.5}}]}];
  {best[[1]], best[[2]]}];

(* ================= SHARED MIRROR ENVELOPE =================
   Deterministic 13-start damped Newton — byte-identical to
   compare_numerical_check.py:mirror_envelope_tau.
   Returns {psiBest, uBest, status} with status = 1 (failed) when no start
   reaches the acceptance test.  *)
unitStarts = {{1., 0., 0.}, {-1., 0., 0.}, {0., 1., 0.}, {0., -1., 0.},
   {0., 0., 1.}, {0., 0., -1.},
   {1., 1., 1.}/Sqrt[3.], {-1., -1., -1.}/Sqrt[3.],
   {1., -1., 1.}/Sqrt[3.], {-1., 1., -1.}/Sqrt[3.]};

newtonFrom[zbar_, dF_, c_, tau_, u0_] := Module[{u = u0, cv, z, g, sig, gr,
   Hg, psiGrad, psiHess, du, rn, step, cur, accept, unew, gnew, pnew,
   decr, psi, eig, okNow},
  cv = False;
  Do[
   z = zbar + u;
   g = gFun[z, dF]; sig = sigmoidTau[g, tau];
   gr = gradG[z]; Hg = hessG[z];
   psiGrad = sig*gr + u/c;
   rn = Norm[psiGrad];
   cv = rn < 1*^-10 (1 + Norm[u]);
   If[cv, Break[]];
   psiHess = sig*Hg + (sig (1 - sig)/tau)*Outer[Times, gr, gr] +
     IdentityMatrix[3]/c;
   du = Quiet[LinearSolve[psiHess, -psiGrad]];
   If[! (NumericQ[du[[1]]] && NumericQ[du[[2]]] && NumericQ[du[[3]]]),
    du = -0.5 c psiGrad];
   (* backtracking (identical acceptance rule) *)
   step = 1.; cur = softplusTau[g, tau] + Norm[u]^2/(2 c);
   accept = False;
   Do[
    unew = u + step*du;
    gnew = gFun[zbar + unew, dF];
    pnew = softplusTau[gnew, tau] + Norm[unew]^2/(2 c);
    decr = pnew <= cur + 1*^-12 Max[1., Abs[cur]];
    If[decr, u = unew; cur = pnew; accept = True; Break[],
     step = 0.5 step],
    {10}];
   (* LM fallback *)
   If[! accept, u = u - 0.5 c psiGrad],
   {25}];
  z = zbar + u;
  g = gFun[z, dF]; sig = sigmoidTau[g, tau];
  gr = gradG[z]; Hg = hessG[z];
  psi = softplusTau[g, tau] + Norm[u]^2/(2 c);
  psiGrad = sig*gr + u/c;
  rn = Norm[psiGrad]/(1 + Norm[u]);
  psiHess = sig*Hg + (sig (1 - sig)/tau)*Outer[Times, gr, gr] +
    IdentityMatrix[3]/c;
  eig = Min[Eigenvalues[psiHess]];
  okNow = (rn < 3*^-8) && (eig > -1*^-10) &&
    (NumericQ[u[[1]]] && NumericQ[u[[2]]] && NumericQ[u[[3]]]);
  If[okNow, {psi, u}, {Infinity, u}]];

tauEnvelopeMirror[zbar_List, dF_, c_, tau_] := Module[{grad0, starts, best,
   uBest, res},
  grad0 = gradG[zbar];
  starts = Join[{{0., 0., 0.}}, {-c grad0, c grad0}, c*unitStarts];
  best = Infinity; uBest = {0., 0., 0.};
  Do[
   res = newtonFrom[zbar, dF, c, tau, u0];
   If[res[[1]] <= best + 1*^-12 Max[1., Abs[best]],
    best = res[[1]]; uBest = res[[2]]],
   {u0, starts}];
  {best, uBest, If[best == Infinity, 1, 0]}];

(* ================= SHARED MIRROR MAP ================= *)
mirrorSaddleMap[x_List, Delta_, alpha_, dF_, tau_, lam_, nNodes_,
  sign_: -1] :=
 Module[{nodes, wts, M, q, chi, c, sq, grid, wts3, zbar, env, okList,
   ghatList, uList, nFail, ww, termM, termQ, termChi, Mnew, qnew, chinew},
  {M, q, chi} = x;
  {nodes, wts} = ghNodes[nNodes];
  c = Delta^2*chi; sq = Sqrt[Max[q, 10^-12]];
  grid = Flatten[Table[{nodes[[i]], nodes[[j]], nodes[[k]]},
     {i, nNodes}, {j, nNodes}, {k, nNodes}], 2];
  wts3 = Flatten[Outer[Times, wts, wts, wts]];
  zbar = Table[{1.0*M, -1.0*M, 1.0*M} + Delta*sq*v, {v, grid}];
  env = tauEnvelopeMirror[#, dF, c, tau] & /@ zbar;
  okList = Map[Last[#] == 0 &, env];
  nFail = Count[okList, False];
  ghatList = Table[Module[{zz, gg, sig, grr},
     If[okList[[k]],
      zz = zbar[[k]] + env[[k, 2]];
      gg = gFun[zz, dF]; sig = sigmoidTau[gg, tau]; grr = gradG[zz];
      sig*grr,
      {0., 0., 0.}]], {k, Length[grid]}];
  uList = Table[If[okList[[k]], env[[k, 2]], {0., 0., 0.}],
    {k, Length[grid]}];
  ww = wts3*Boole[okList];
  If[Total[ww] > 0 && nFail > 0, ww = ww/Total[ww]];
  termM = Total[ww*Map[Total[#*{1, -1, 1}] &, ghatList]];
  termQ = Total[ww*MapThread[Dot, {grid, ghatList}]];
  termChi = Total[ww*Map[Total[#^2] &, uList]];
  Mnew = sign*alpha*1.0*chi*termM;
  chinew = If[(lam + (alpha*Delta/sq)*termQ) > 0,
    1/(lam + (alpha*Delta/sq)*termQ), Indeterminate];
  qnew = Mnew^2 + (alpha/Delta^2)*termChi;
  {{Mnew, qnew, chinew}, nFail}];

(* ---- Gauss-Hermite nodes/weights for the STANDARD Gaussian measure
   (matches numpy.polynomial.hermite.hermgauss: nodes = Sqrt[2]*evals,
   weights = first-eigenvector-component squared). ---- *)
ghNodes[n_] := Module[{mat, ev, vecs},
  mat = SparseArray[{Band[{1, 1}] -> 0.0,
     Band[{1, 2}] -> Sqrt[Range[n - 1]/2.0],
     Band[{2, 1}] -> Sqrt[Range[n - 1]/2.0]}, {n, n}];
  {ev, vecs} = Eigensystem[N[mat, 40]];
  {Sqrt[2]*ev, (vecs[[All, 1]])^2}];

(* ---- u-integral at finite beta: adaptive 3-D NIntegrate with an
   explicit error estimate from IntegrationMonitor ---- *)
uIntegral[zbar_List, dF_, c_, tau_, beta_] := Module[{eps2 = c/beta, val,
   errs, errEst},
  {val, errs} = Reap[NIntegrate[
     Exp[-beta*softplusTau[gFun[zbar + Sqrt[eps2]*{u1, u2, u3}, dF], tau]]*
      Exp[-((u1^2 + u2^2 + u3^2)/2)]/(2 Pi)^(3/2),
     {u1, -Infinity, Infinity}, {u2, -Infinity, Infinity},
     {u3, -Infinity, Infinity}, WorkingPrecision -> 20,
     PrecisionGoal -> 12, AccuracyGoal -> 12,
     Method -> {"GlobalAdaptive", "MaxErrorIncreases" -> 10000},
     IntegrationMonitor :> Function[{regions},
       Sow[Total[Map[#["Error"] &, regions]]]]]];
  errEst = If[errs === {} || ! NumericQ[Last[Flatten[errs]]], Infinity,
    Last[Flatten[errs]]];
  {val, errEst}];

(* ---- three genuinely different cases ---- *)
cases = {{0.6, 0.7, 1.3}, {1.0, 0.5, 2.1}, {0.4, 1.2, 1.7}};
(* different random field points (reproducible via SeedRandom[7]) *)
zbars = Table[RandomReal[{-1.5, 1.5}, 3], {3}];
lam = 0.8; tau = 0.25; beta = 20.0; c0 = 0.55; nNodes = 7;
(* fixed test points for the map-consistency check (one per case; the same
   constants appear in compare_numerical_check.py) *)
mapPoints = {{0.5, 0.6, 1.0}, {1.0, 1.5, 0.9}, {0.3, 0.4, 1.2}};

(* read the Python fixed points written by --prep *)
inputFile = "mma_input.csv";
pyFps = Association[];
If[FileExistsQ[inputFile],
  Module[{raw},
   raw = Drop[Import[inputFile, "CSV"], 1];
   Do[
    pyFps[ToExpression[raw[[i, 1]]]] =
      ToExpression /@ raw[[i, {9, 10, 11}]],
    {i, 1, Length[raw]}]]];

ok = True;
csv = {"case,Delta,alpha,dF,tau,zbar1,zbar2,zbar3,integral,integralErr,envelope,mapM,mapQ,mapChi,nFailAtTest,mapAtPyM,mapAtPyQ,mapAtPyChi,nFailAtPy,mmaMapResidualAtPy"};
Do[
  {Delta, alpha, dF} = cases[[ci]];
  zbar = zbars[[ci]];
  (* integral (with bounded error estimate) *)
  integ = uIntegral[zbar, dF, c0, tau, beta];
  If[! (NumericQ[integ[[1]]] && NumericQ[integ[[2]]] &&
      integ[[2]] <= Max[1*^-6 Abs[integ[[1]]], 1*^-9]),
   ok = False;
   Print["case ", ci, ": integral FAIL (non-numeric or unbounded error)"]];
  (* independent FindMinimum envelope at the field point *)
  envp = tauEnvelope[zbar, dF, c0, tau];
  If[! NumericQ[envp[[1]]], ok = False;
   Print["case ", ci, ": envelope FAIL (non-numeric)"]];
  (* SHARED mirror map at the fixed test point *)
  mapAt = mirrorSaddleMap[mapPoints[[ci]], Delta, alpha, dF, tau, lam,
    nNodes];
  nFailTest = mapAt[[2]];
  If[! (NumericQ[mapAt[[1, 1]]] && NumericQ[mapAt[[1, 2]]] &&
      NumericQ[mapAt[[1, 3]]]),
   ok = False; Print["case ", ci, ": map@test-pt FAIL (non-numeric)"]];
  (* SHARED mirror map at the Python fixed point (from mma_input.csv) *)
  fpPt = Lookup[pyFps, ci, {Indeterminate, Indeterminate, Indeterminate}];
  mapAtPy = mirrorSaddleMap[fpPt, Delta, alpha, dF, tau, lam, nNodes];
  nFailPy = mapAtPy[[2]];
  resMma = If[NumericQ[mapAtPy[[1, 1]]] && NumericQ[mapAtPy[[1, 2]]] &&
      NumericQ[mapAtPy[[1, 3]]] && NumericQ[fpPt[[1]]] &&
      NumericQ[fpPt[[2]]] && NumericQ[fpPt[[3]]],
    Norm[mapAtPy[[1]] - fpPt]/Max[Norm[fpPt], 1*^-10], Indeterminate];
  If[! NumericQ[resMma], ok = False;
   Print["case ", ci, ": fixed-pt residual FAIL (non-numeric)"]];
  csv = Append[csv, StringJoin[Riffle[Flatten[{
       ToString[ci],
       ToString /@ {Delta, alpha, dF, tau},
       ToString[CForm[#]] & /@ {zbar[[1]], zbar[[2]], zbar[[3]],
         integ[[1]], integ[[2]], envp[[1]],
         mapAt[[1, 1]], mapAt[[1, 2]], mapAt[[1, 3]]},
       ToString[nFailTest],
       ToString[CForm[#]] & /@ {mapAtPy[[1, 1]], mapAtPy[[1, 2]],
         mapAtPy[[1, 3]]},
       ToString[nFailPy],
       ToString[CForm[resMma]]}], ","]]];
  Print["case ", ci, ": integral=", N[integ[[1]]],
   " integralErr=", N[integ[[2]]], " envelope=", N[envp[[1]]],
   " map@", mapPoints[[ci]], "=", N[mapAt[[1]]],
   " nFailTest=", nFailTest,
   " res@pyFp=", N[resMma], " nFailPy=", nFailPy],
  {ci, 1, 3}];

(* ---- meta-tests (revision 14.4): deliberately broken formulas must be
   REJECTED (differ from the correct result beyond tolerance), otherwise
   the verification framework itself cannot detect wrong formulas. ----
   (1) wrong integrand: shift g -> g + 1 inside softplus;
   (2) broken map: M-term sign flipped (sign = +1 in mirrorSaddleMap). ---- *)
Module[{correctI, wrongI, correctM, brokenM, pt = mapPoints[[1]],
   pr = cases[[1]]},
  correctI = uIntegral[zbars[[1]], pr[[3]], c0, tau, beta];
  wrongI = Quiet[NIntegrate[
     Exp[-beta*softplusTau[gFun[zbars[[1]] +
          Sqrt[c0/beta]*{u1, u2, u3}, pr[[3]]] + 1.0, tau]]*
      Exp[-((u1^2 + u2^2 + u3^2)/2)]/(2 Pi)^(3/2),
     {u1, -Infinity, Infinity}, {u2, -Infinity, Infinity},
     {u3, -Infinity, Infinity}, WorkingPrecision -> 20,
     PrecisionGoal -> 12, AccuracyGoal -> 12,
     Method -> {"GlobalAdaptive", "MaxErrorIncreases" -> 10000}]];
  If[NumericQ[wrongI] &&
    Abs[wrongI - correctI[[1]]] > 1*^-6 Max[Abs[correctI[[1]]], 1*^-30],
   Print["META (integral): wrong formula rejected -> framework OK"],
   ok = False;
   Print["META FAIL (integral): wrong formula NOT rejected"]];
  correctM = mirrorSaddleMap[pt, pr[[1]], pr[[2]], pr[[3]], tau, lam,
    nNodes][[1]];
  brokenM = mirrorSaddleMap[pt, pr[[1]], pr[[2]], pr[[3]], tau, lam,
    nNodes, +1][[1]];
  If[NumericQ[Norm[correctM]] && NumericQ[Norm[brokenM]] &&
    Norm[brokenM - correctM] > 1*^-6 Max[Norm[correctM], 1*^-10],
   Print["META (map): broken map rejected -> framework OK"],
   ok = False;
   Print["META FAIL (map): broken map NOT rejected"]]];

(* write the CSV line by line: Export would wrap the whole string in ONE
   quoted cell and silently break every downstream parser *)
outStr = OpenWrite["zero_T_numerical_check_out.csv"];
Scan[WriteString[outStr, #, "\n"] &, csv];
Close[outStr];
Print["wrote zero_T_numerical_check_out.csv"];
Exit[If[ok, 0, 1]];
