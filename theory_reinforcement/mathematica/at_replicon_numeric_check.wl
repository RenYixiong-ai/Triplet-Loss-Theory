(* ::Package:: *)
(* at_replicon_numeric_check.wl -- NIntegrate check of the C_ij identity for the
   model H (moved out of at_replicon_check.wl because the 3D adaptive quadrature
   of the sharply peaked thermal weight is expensive).
   Run: wolframscript -file at_replicon_numeric_check.wl
*)
$log = {};
say[s_] := (AppendTo[$log, s]; WriteString[OutputStream["stdout", 1], s, "\n"]);
$pass = 0; $fail = 0;
check[name_, cond_] := Module[{c = TrueQ[cond]},
   If[c, $pass++, $fail++];
   say[StringJoin["[", If[c, "PASS", "FAIL"], "] ", name]]];
$dir = DirectoryName[$InputFileName]; If[$dir === "", $dir = "."];
say["=== at_replicon_numeric_check.wl ==="];
say["date: " <> DateString[]];
(* ------------------------------------------------------------------ *)
(* #4  numeric instantiation with the model H: C_12 from the identity    *)
(*     vs a direct finite-difference second derivative of Log B          *)
(* ------------------------------------------------------------------ *)
tau = 0.25; beta = 20.; Delta = 0.5; m0 = 1.; dFv = 1.;
sig[s_] := 1/(1 + Exp[-s/tau]);
phi[s_] := tau Log[1 + Exp[s/tau]];
gm[z1_, z2_, z3_] := (Tanh[z1] - Tanh[z3])^2 - (Tanh[z1] - Tanh[z2])^2 + dFv;
Hmod[z1_, z2_, z3_] := phi[gm[z1, z2, z3]];
z0 = {0.42, -0.31, 0.55};
opts = {Method -> "GlobalAdaptive", PrecisionGoal -> 6, MaxRecursion -> 10};
Bfun[s1_, s2_, s3_] := NIntegrate[
   Exp[-beta Hmod[z0[[1]] + s1 + u1, z0[[2]] + s2 + u2, z0[[3]] + s3 + u3]]
     Exp[-(u1^2 + u2^2 + u3^2)/2],
   {u1, -4, 4}, {u2, -4, 4}, {u3, -4, 4}, Evaluate[Sequence @@ opts]];
h = 10^-2;
B00 = Bfun[0, 0, 0];
B11 = (Bfun[h, h, 0] - Bfun[h, -h, 0] - Bfun[-h, h, 0] + Bfun[-h, -h, 0])/(4 h^2);
B1 = (Bfun[h, 0, 0] - Bfun[-h, 0, 0])/(2 h);
B2 = (Bfun[0, h, 0] - Bfun[0, -h, 0])/(2 h);
Cfdval = B11/B00 - (B1/B00) (B2/B00);
avg[f_] := NIntegrate[f Exp[-beta Hmod[z0[[1]] + u1, z0[[2]] + u2, z0[[3]] + u3]]
      Exp[-(u1^2 + u2^2 + u3^2)/2], {u1, -4, 4}, {u2, -4, 4}, {u3, -4, 4},
      Evaluate[Sequence @@ opts]]/B00;
zz = {z0[[1]] + u1, z0[[2]] + u2, z0[[3]] + u3};
H1 = D[Hmod[a1, a2, a3], a1] /. {a1 -> zz[[1]], a2 -> zz[[2]], a3 -> zz[[3]]};
H2 = D[Hmod[a1, a2, a3], a2] /. {a1 -> zz[[1]], a2 -> zz[[2]], a3 -> zz[[3]]};
H12 = D[Hmod[a1, a2, a3], a1, a2] /. {a1 -> zz[[1]], a2 -> zz[[2]], a3 -> zz[[3]]};
Cnum = beta^2 (avg[H1 H2] - avg[H1] avg[H2]) - beta avg[H12];
say["   C_12 (identity) = " <> ToString[Cnum] <> " ; C_12 (finite diff of Log B) = " <>
    ToString[Cfdval]];
check["#4  C_12 identity vs finite-difference d^2 Log B (model H, NIntegrate; 5% sanity band)",
   Abs[Cnum - Cfdval] < 5 10^-2 Abs[Cnum]];
check["#4b diagonal C_11 identity matches finite differences",
   Module[{Bd, C11num},
     Bd = (Bfun[h, 0, 0] - 2 B00 + Bfun[-h, 0, 0])/h^2;
     C11num = beta^2 (avg[H1 H1] - avg[H1]^2) - beta avg[
         D[Hmod[a1, a2, a3], a1, a1] /. {a1 -> zz[[1]], a2 -> zz[[2]], a3 -> zz[[3]]}];
     Abs[C11num - (Bd/B00 - (B1/B00)^2)] < 10^-1 Abs[C11num]]];


say[""];
say["SUMMARY: " <> ToString[$pass] <> " PASS, " <> ToString[$fail] <> " FAIL"];
Export[FileNameJoin[{$dir, "at_replicon_numeric_check_result.txt"}], StringRiffle[$log, "\n"]];
If[$fail > 0, Exit[1]];
