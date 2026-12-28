ClearAll["Global`*"];

ensureDir[path_] := If[! DirectoryQ[path], CreateDirectory[path]];
ensureDir["fig"];
ensureDir["data"];

params = <|
   "m" -> 1.0,
   "Delta" -> 0.55,
   "beta" -> 1.5,
   "lambda" -> 0.8,
   "tau" -> 0.25,
   "nGH" -> 3,
   "damping" -> 0.35,
   "maxIter" -> 100,
   "tol" -> 1.*^-3
   |>;

Print["Parameters: ", params];

ghRule[n_Integer] := ghRule[n] = Module[{roots, weights},
    roots = x /. NSolve[HermiteH[n, x] == 0, x, WorkingPrecision -> 40];
    roots = Sort[N[roots, 30]];
    weights =
     N[2^(n - 1) n! Sqrt[Pi]/(n^2 (HermiteH[n - 1, #]^2)) & /@ roots,
      30];
    Transpose[{Sqrt[2] roots, weights/Sqrt[Pi]}]
    ];

nodes = ghRule[params["nGH"]];
grid3 = Tuples[nodes, 3];

gridValues[e_] := e[[All, 1]];
gridWeight[e_] := Times @@ e[[All, 2]];

associationRows[list_List, keys_List] := Prepend[Lookup[#, keys] & /@ list, keys];
stringJoinWith[strs_List, sep_String] := StringJoin[Riffle[strs, sep]];
csvCell[x_?NumericQ] := ToString[CForm[N[x, 16]]];
csvCell[x_String] := "\"" <> StringReplace[x, "\"" -> "\"\""] <> "\"";
csvCell[x_Symbol] := "\"" <> SymbolName[x] <> "\"";
csvCell[x_] := "\"" <> StringReplace[ToString[x, InputForm], "\"" -> "\"\""] <> "\"";
writeCSV[path_String, rows_List] := Export[path,
   stringJoinWith[stringJoinWith[csvCell /@ #, ","] & /@ rows, "\n"],
   "Text"];

sigmoid[s_?NumericQ] := Which[s > 40., 1., s < -40., 0.,
   True, 1./(1. + Exp[-s])];

softplusFromG[g_?NumericQ, tau_?NumericQ] := Module[{a = g/tau},
   tau*If[a > 0., a + Log[1. + Exp[-a]], Log[1. + Exp[a]]]
   ];

localQuantities[z1_?NumericQ, z2_?NumericQ, z3_?NumericQ,
   dF_?NumericQ] := Module[
   {tau = params["tau"], t1, t2, t3, s1, s2, s3, g, lam, h, g1, g2,
    g3, g11, g22, g33, g12, g13, g23, grad, hess},
   t1 = Tanh[z1]; t2 = Tanh[z2]; t3 = Tanh[z3];
   s1 = 1. - t1^2; s2 = 1. - t2^2; s3 = 1. - t3^2;
   g = (t1 - t3)^2 - (t1 - t2)^2 + dF;
   lam = sigmoid[g/tau];
   h = softplusFromG[g, tau];
   g1 = 2. (t2 - t3) s1;
   g2 = 2. (t1 - t2) s2;
   g3 = 2. (t3 - t1) s3;
   g11 = -4. t1 (t2 - t3) s1;
   g22 = -2. s2^2 - 4. t2 (t1 - t2) s2;
   g33 = 2. s3^2 - 4. t3 (t3 - t1) s3;
   g12 = 2. s1 s2;
   g13 = -2. s1 s3;
   g23 = 0.;
   grad = {g1, g2, g3};
   hess = lam*{{g11, g12, g13}, {g12, g22, g23}, {g13, g23, g33}} +
     (lam (1. - lam)/tau) Outer[Times, grad, grad];
   <|"H" -> h, "grad" -> lam grad, "hess" -> hess|>
   ];

thermalStats[M_?NumericQ, q_?NumericQ, Q_?NumericQ, dF_?NumericQ,
   v_List, y1_Integer] := Module[
   {m = params["m"], del = params["Delta"], beta = params["beta"],
    y = {y1, -y1, y1}, qMinus, sqrtQ, sqrtQM, rows, weights, z,
    loc, boltz, norm, avgGrad, avgHess, avgGradOuter, avgTraceTerm},
   qMinus = Max[q - Q, 10^-8];
   sqrtQ = Sqrt[Max[Q, 10^-8]];
   sqrtQM = Sqrt[qMinus];
   rows = Table[
     With[{u = gridValues[ue], wu = gridWeight[ue]},
     z = Table[m*y[[i]]*M + del*sqrtQ*v[[i]] + del*sqrtQM*u[[i]],
       {i, 1, 3}];
     loc = localQuantities[z[[1]], z[[2]], z[[3]], dF];
     boltz = Exp[-beta*loc["H"]];
     {wu*boltz, loc["grad"], loc["hess"]}],
     {ue, grid3}
     ];
   weights = rows[[All, 1]];
   norm = Total[weights];
   If[norm <= 0 || ! NumericQ[norm], Return[$Failed]];
   avgGrad = Total[MapThread[#1 #2 &, {weights, rows[[All, 2]]}]]/norm;
   avgHess = Total[MapThread[#1 #2 &, {weights, rows[[All, 3]]}]]/norm;
   avgGradOuter =
    Total[MapThread[#1 Outer[Times, #2, #2] &, {weights, rows[[All, 2]]}]]/
     norm;
   avgTraceTerm =
    Tr[avgHess] - beta*(avgGradOuter[[1, 1]] + avgGradOuter[[2, 2]] +
        avgGradOuter[[3, 3]]);
   <|"avgGrad" -> avgGrad, "avgHess" -> avgHess,
    "avgGradOuter" -> avgGradOuter, "avgTraceTerm" -> avgTraceTerm|>
   ];

rsObservables[M_?NumericQ, q_?NumericQ, Q_?NumericQ, dF_?NumericQ,
   alpha_?NumericQ] := Module[
   {m = params["m"], del = params["Delta"], beta = params["beta"], outer,
    res, y1, v, wv, stat, grad, cmat, KAT, mTerm, qTerm, QTerm},
   outer = Reap[
      Do[
       y1 = yy;
       Do[
        v = gridValues[ve];
        wv = gridWeight[ve]/2.;
        stat = thermalStats[M, q, Q, dF, v, y1];
        If[stat === $Failed, Continue[]];
        grad = stat["avgGrad"];
        cmat = beta^2 (stat["avgGradOuter"] - Outer[Times, grad, grad]) -
          beta stat["avgHess"];
        Sow[<|"w" -> wv, "y1" -> y1, "grad" -> grad,
          "traceTerm" -> stat["avgTraceTerm"],
          "K" -> Total[Flatten[cmat^2]]|>],
        {ve, grid3}]
       ,
       {yy, {1, -1}}]][[2]];
   If[Length[outer] == 0, Return[$Failed]];
   res = outer[[1]];
   mTerm =
    Total[(#["w"]*(#["y1"]*(#["grad"][[1]] + #["grad"][[3]]) -
           #["y1"]*#["grad"][[2]])) & /@ res];
   qTerm = Total[(#["w"]*#["traceTerm"]) & /@ res];
   QTerm = Total[(#["w"]*Total[#["grad"]^2]) & /@ res];
   KAT = Total[(#["w"]*#["K"]) & /@ res];
   <|
    "Mh" -> -alpha*beta*m*mTerm,
    "qh" -> alpha*beta*del^2*qTerm/2.,
    "Qh" -> -alpha*beta^2*del^2*QTerm,
    "KAT" -> KAT
    |>
   ];

rsMap[var_List, dF_?NumericQ, alpha_?NumericQ] := Module[
   {M, q, Q, obs, Mh, qh, Qh, A, qNew, QNew, MNew},
   {M, q, Q} = var[[1 ;; 3]];
   If[q <= 0 || Q < 0 || q <= Q, Return[$Failed]];
   obs = rsObservables[M, q, Q, dF, alpha];
   If[obs === $Failed, Return[$Failed]];
   {Mh, qh, Qh} = obs /@ {"Mh", "qh", "Qh"};
   A = 2 qh - Qh + params["beta"] params["lambda"];
   If[A <= 10^-6 || ! NumericQ[A], Return[$Failed]];
   QNew = (Mh^2 - Qh)/A^2;
   qNew = 1./A + QNew;
   MNew = Mh/A;
   If[! And @@ (NumericQ /@ {MNew, qNew, QNew, Mh, qh, Qh}),
    Return[$Failed]];
   <|"target" -> {MNew, qNew, Max[10^-8, Min[QNew, qNew - 10^-8]], Mh,
      qh, Qh}, "obs" -> obs, "A" -> A|>
   ];

solveRS[dF_?NumericQ, alpha_?NumericQ, init_List] := Module[
   {var = init, damp = params["damping"], max = params["maxIter"],
    tol = params["tol"], k, mapped, target, res = Infinity, status = "max"},
   Do[
    mapped = rsMap[var, dF, alpha];
    If[mapped === $Failed, status = "failed"; Break[]];
    target = mapped["target"];
    res = Norm[target - var]/Max[1., Norm[var]];
    var = (1 - damp) var + damp target;
    var[[2]] = Max[var[[2]], 10^-5];
    var[[3]] = Max[10^-8, Min[var[[3]], var[[2]] - 10^-6]];
    If[res < tol, status = "converged"; Break[]],
    {k, 1, max}];
   mapped = rsMap[var, dF, alpha];
   If[mapped === $Failed,
    <|"status" -> "failed", "dF" -> dF, "alpha" -> alpha|>,
    With[{obs = mapped["obs"], A = mapped["A"],
      del = params["Delta"], beta = params["beta"]},
     <|"status" -> status, "dF" -> dF, "alpha" -> alpha,
      "M" -> var[[1]], "q" -> var[[2]], "Q" -> var[[3]],
      "Mh" -> var[[4]], "qh" -> var[[5]], "Qh" -> var[[6]],
      "A" -> A, "KAT" -> obs["KAT"],
      "lambdaAT" -> A^2 - alpha*del^4*obs["KAT"],
      "residual" -> res|>
     ]]
   ];

accuracy[M_?NumericQ, q_?NumericQ] :=
  CDF[NormalDistribution[0, 1], params["m"]*M/(params["Delta"]*Sqrt[q])];

distances[M_?NumericQ, q_?NumericQ] := Module[{mu, nu, f},
   f[u_] := Tanh[params["m"]*M + params["Delta"]*Sqrt[q]*u];
   mu = Total[(#[[2]]*f[#[[1]]]) & /@ nodes];
   nu = Total[(#[[2]]*f[#[[1]]]^2) & /@ nodes];
   <|"Dplus2" -> 2 (nu - mu^2), "Dminus2" -> 2 (nu + mu^2)|>
   ];

(* A restricted 1RSB/RFOT diagnostic.  This is not a full Parisi solver.
   It asks whether a finite q1-q0 perturbation around the RS saddle lowers
   the nested single-triplet state potential at x<1. *)
oneRSBRestrictedEnergy[M_?NumericQ, q_?NumericQ, q0_?NumericQ,
   q1_?NumericQ, dF_?NumericQ, alpha_?NumericQ, xPar_?NumericQ] :=
  Module[{m = params["m"], del = params["Delta"], beta = params["beta"],
    ylist = {1, -1}, q01, q11, qPrivate, val = 0., y, v, wv, r, wr,
    u, wu, z, loc, bu, br},
   If[!(0 < xPar <= 1 && 0 <= q0 <= q1 <= q), Return[Indeterminate]];
   q01 = Max[q0, 10^-8];
   q11 = Max[q1 - q0, 10^-8];
   qPrivate = Max[q - q1, 10^-8];
   Do[
    Do[
     v = gridValues[ve];
     wv = gridWeight[ve];
     br = 0.;
     Do[
      r = gridValues[re];
      wr = gridWeight[re];
      bu = 0.;
      Do[
       u = gridValues[ue];
       wu = gridWeight[ue];
       z = Table[
         m*If[i == 2, -y, y]*M +
          del*(Sqrt[q01]*v[[i]] + Sqrt[q11]*r[[i]] +
             Sqrt[qPrivate]*u[[i]]),
         {i, 1, 3}];
       loc = localQuantities[z[[1]], z[[2]], z[[3]], dF];
       bu += wu*Exp[-beta*loc["H"]],
       {ue, grid3}];
      br += wr*bu^xPar,
      {re, grid3}];
     val += (wv/2.)*Log[Max[br, 10^-300]],
     {ve, grid3}],
    {y, ylist}];
   alpha*val/xPar
   ];

restrictedRFOTScan[sol_Association] := Module[
   {M = sol["M"], q = sol["q"], Q = sol["Q"], dF = sol["dF"],
    alpha = sol["alpha"], rsE, candidates, best},
   rsE = oneRSBRestrictedEnergy[M, q, Q, Q, dF, alpha, 1.0];
   candidates = Flatten[
     Table[
      With[{q1 = Min[q - 10^-5, Q + r]},
       If[q1 <= Q, Nothing,
        <|"x" -> x, "r" -> q1 - Q,
         "deltaPsiE" ->
          oneRSBRestrictedEnergy[M, q, Q, q1, dF, alpha, x] - rsE|>]],
      {x, {0.6, 0.9}},
      {r, {0.05, 0.2}}],
     1];
   best = Last@SortBy[candidates, #["deltaPsiE"] &];
   Join[<|"rsEnergy" -> rsE, "bestDeltaPsiE" -> best["deltaPsiE"],
     "bestX" -> best["x"], "bestR" -> best["r"],
     "RFOTEvidence" -> If[best["deltaPsiE"] > 10^-3, "possible", "none"]|>,
    <|"scan" -> candidates|>]
   ];

initial = {0.35, 1.0, 0.08, 0.25, 0.7, -0.05};
dFList = N@Range[-0.5, 6.0, 0.5];
theoryAlphaList = N@{0.2, 1.0};
alpha0 = 1.0;

Print["Solving RS continuation versus dF for alpha values used in neural simulations..."];
rsSolutions = Flatten[
   Table[
    Reap[
       Module[{init = initial, sol, ds},
        Do[
         sol = solveRS[dF, al, init];
         If[KeyExistsQ[sol, "M"],
          ds = distances[sol["M"], sol["q"]];
          sol = Join[sol, ds, <|"accuracy" -> accuracy[sol["M"], sol["q"]],
             "marginGap2" -> ds["Dminus2"] - ds["Dplus2"],
             "kappa" -> params["m"]*sol["M"]/Sqrt[sol["q"]]|>];
          init = {sol["M"], sol["q"], sol["Q"], sol["Mh"], sol["qh"],
            sol["Qh"]};
          Sow[sol];
          Print["alpha=", al, " dF=", dF, " status=", sol["status"],
           " residual=", NumberForm[sol["residual"], {4, 2}],
           " lambdaAT=", NumberForm[sol["lambdaAT"], {5, 3}]],
          Print["alpha=", al, " dF=", dF, " failed"]]
         ,
         {dF, dFList}]]][[2, 1]],
    {al, theoryAlphaList}], 1];

rsSolutionsAlpha1 = Select[rsSolutions, Abs[#["alpha"] - alpha0] < 10^-8 &];

rsKeys = {"dF", "alpha", "status", "M", "q", "Q", "Mh", "qh", "Qh", "A",
   "KAT", "lambdaAT", "accuracy", "Dplus2", "Dminus2", "marginGap2",
   "kappa", "residual"};
writeCSV["data/rs_solutions.csv", associationRows[rsSolutions, rsKeys]];
writeCSV["data/extended_rs_scan.csv", associationRows[rsSolutions, rsKeys]];

rsPlot = ListLinePlot[
   {
    ({#["dF"], #["M"]} & /@ rsSolutionsAlpha1),
    ({#["dF"], #["q"]} & /@ rsSolutionsAlpha1),
    ({#["dF"], #["Q"]} & /@ rsSolutionsAlpha1)
    },
   Frame -> True,
   FrameLabel -> {"d_F", "RS order parameters"},
   PlotLegends -> {"M", "q", "Q"},
   PlotTheme -> "Scientific",
   ImageSize -> 430
   ];
Export["fig/rs_order_parameters_vs_dF.pdf", rsPlot];

katPlot = ListLinePlot[
   {
    ({#["dF"], #["KAT"]} & /@ rsSolutionsAlpha1),
    ({#["dF"], #["lambdaAT"]} & /@ rsSolutionsAlpha1)
    },
   Frame -> True,
   FrameLabel -> {"d_F", "AT quantities"},
   PlotLegends -> {"K_AT", "lambda_AT"},
   PlotTheme -> "Scientific",
   ImageSize -> 430
   ];
Export["fig/kat_lambda_vs_dF.pdf", katPlot];

Print["Computing expanded AT grid.  The alpha range is extended until the lambda_AT=0 contour crosses the plotted window..."];
alphaGrid = N@{0.2, 0.8, 1.2, 1.6, 2.0, 2.4, 2.8, 3.2, 3.6, 4.0, 4.4,
    5.0};
dFGrid = N@Range[-0.5, 2.5, 0.25];
atGrid = Reap[
    Do[
     Module[{init = initial, sol},
      Print["  AT row alpha=", al];
      Do[
       sol = solveRS[dF, al, init];
       If[KeyExistsQ[sol, "lambdaAT"],
        Sow[{dF, al, sol["lambdaAT"]}];
        init = {sol["M"], sol["q"], sol["Q"], sol["Mh"], sol["qh"],
          sol["Qh"]};
        ];
       ,
       {dF, dFGrid}]
      ],
     {al, alphaGrid}]][[2, 1]];
writeCSV["data/at_grid.csv", Prepend[atGrid, {"dF", "alpha", "lambdaAT"}]];
writeCSV["data/extended_at_grid.csv",
  Prepend[atGrid, {"dF", "alpha", "lambdaAT"}]];

atLinePoints = Reap[
    Do[
     Module[{vals, pairs, a1, a2, l1, l2, across},
      vals = SortBy[Select[atGrid, Abs[#[[1]] - dF] < 10^-10 &],
        #[[2]] &];
      pairs = Partition[vals, 2, 1];
      Do[
       {a1, l1} = pair[[1, {2, 3}]];
       {a2, l2} = pair[[2, {2, 3}]];
       across = (l1 == 0) || (l1*l2 < 0);
       If[across,
        Sow[{dF, a1 - l1*(a2 - a1)/(l2 - l1)}]],
       {pair, pairs}]
      ],
     {dF, dFGrid}]][[2]];
atLinePoints = If[Length[atLinePoints] == 0, {}, atLinePoints[[1]]];
writeCSV["data/at_line_points.csv", Prepend[atLinePoints, {"dF", "alphaAT"}]];

atVals = atGrid[[All, 3]];
atLinePlot =
  If[Length[atLinePoints] == 0,
   ListDensityPlot[
    atGrid,
    Frame -> True,
    FrameLabel -> {"d_F", "\[Alpha]"},
    PlotLegends -> Automatic,
    PlotTheme -> "Scientific",
    ImageSize -> 430,
    PlotLabel ->
     If[Min[atVals] > 0, "lambda_AT>0 in scanned window: no AT line",
      "lambda_AT<0 in scanned window"],
    Epilog ->
     If[Min[atVals] > 0,
      {Inset[Style["RS stable in scanned window", 14, Black,
         Background -> White], Scaled[{0.55, 0.85}]]}, {}]
    ],
   Show[
    ListDensityPlot[
     atGrid,
     Frame -> True,
     FrameLabel -> {"d_F", "\[Alpha]"},
     PlotLegends -> Automatic,
     PlotTheme -> "Scientific",
     ImageSize -> 430,
     ColorFunction -> "SolarColors"],
    ListLinePlot[
     atLinePoints,
     PlotStyle -> {Red, Thick},
     PlotMarkers -> Automatic],
    Graphics[{Inset[Style["AT line: lambda_AT=0",
        13, Red, Background -> White], Scaled[{0.62, 0.88}]]}]
    ]
   ];
Export["fig/at_line_dF_alpha.pdf", atLinePlot];
Export["fig/at_line_dF_alpha_expanded.pdf", atLinePlot];

Print["Running restricted 1RSB/RFOT scan on representative RS solutions..."];
representativeSolutions =
  Select[rsSolutionsAlpha1, MemberQ[{0., 2., 4.}, N[#["dF"]]] &];
rfotResults = Table[
   With[{scan = restrictedRFOTScan[sol]},
    Join[KeyTake[sol, {"dF", "alpha", "lambdaAT"}],
     KeyDrop[scan, {"scan"}]]],
   {sol, representativeSolutions}];
rfotKeys = {"dF", "alpha", "lambdaAT", "rsEnergy", "bestDeltaPsiE",
   "bestX", "bestR", "RFOTEvidence"};
writeCSV["data/restricted_1rsb_scan.csv", associationRows[rfotResults, rfotKeys]];
writeCSV["data/extended_1rsb_scan.csv", associationRows[rfotResults, rfotKeys]];

rfotPlot = ListPlot[
   ({#["dF"], #["bestDeltaPsiE"]} & /@ rfotResults),
   Frame -> True,
   FrameLabel -> {"d_F", "best restricted 1RSB Delta Psi_E"},
   PlotTheme -> "Scientific",
   ImageSize -> 430,
   Epilog -> {Dashed, Gray, Line[{{Min[dFList], 0}, {Max[dFList], 0}}]}
   ];
Export["fig/restricted_1rsb_rfot_scan.pdf", rfotPlot];

Print["RS solutions summary:"];
Print[TableForm[Lookup[#, {"dF", "status", "M", "q", "Q", "KAT", "lambdaAT",
       "accuracy"}] & /@ rsSolutions,
  TableHeadings -> {None, {"dF", "status", "M", "q", "Q", "KAT", "lambdaAT",
     "accuracy"}}]];
Print["Restricted 1RSB scan summary:"];
Print[TableForm[Lookup[#, rfotKeys] & /@ rfotResults,
  TableHeadings -> {None, rfotKeys}]];

Print["Exported files:"];
Print["data/rs_solutions.csv"];
Print["data/extended_rs_scan.csv"];
Print["data/at_grid.csv"];
Print["data/extended_at_grid.csv"];
Print["data/at_line_points.csv"];
Print["data/restricted_1rsb_scan.csv"];
Print["data/extended_1rsb_scan.csv"];
Print["fig/rs_order_parameters_vs_dF.pdf"];
Print["fig/kat_lambda_vs_dF.pdf"];
Print["fig/at_line_dF_alpha.pdf"];
Print["fig/at_line_dF_alpha_expanded.pdf"];
Print["fig/restricted_1rsb_rfot_scan.pdf"];
Print["solve_rs_at_1rsb.wl completed."];
