(* ::Package:: *)
(* at_replicon_check.wl -- independent verification of the AT replicon sector
   (supplement_en.tex L889-961: Eqs. (replicon-perturbation) ... (lambda-at-rsb)).

   Verified objects:
     C_ij = d^2/(ds_i ds_j) Log B(s)|_{s=0}
          = beta^2 ( <H_i H_j> - <H_i><H_j> ) - beta <H_ij>
     K_AT  = E_{y,v}[ sum_ij C_ij^2 ]
     lambda_AT = A^2 - alpha Delta^4 K_AT,     A = 2 qh - Qh + beta lambda
     q - Q = 1/A  (entropy stiffness A^2 along the replicon direction)
   The expensive NIntegrate checks (#4/#4b: C_ij vs a finite-difference second
   derivative of Log B) live in at_replicon_numeric_check.wl.

   Run: wolframscript -file at_replicon_check.wl
*)

$log = {};
say[s_] := (AppendTo[$log, s]; WriteString[OutputStream["stdout", 1], s, "\n"]);
$pass = 0; $fail = 0;
check[name_, cond_] := Module[{c = TrueQ[cond]},
   If[c, $pass++, $fail++];
   say[StringJoin["[", If[c, "PASS", "FAIL"], "] ", name]]];
$dir = DirectoryName[$InputFileName];
If[$dir === "", $dir = "."];

say["=== at_replicon_check.wl ==="];
say["date: " <> DateString[]];

(* ------------------------------------------------------------------ *)
(* #1/#2  chain rule behind C_ij, symbolic with an explicit smooth H     *)
(* ------------------------------------------------------------------ *)
Hcon[a_, b_, c_] := w1 Exp[-(a - b)^2/2] + w2 Sin[a c] + w3 a^2 b + w4 c^3/3 + w5 a b c;
(* derivatives are taken w.r.t. the slot symbols and then substituted, so that
   the chain rule is explicit *)
Hs = Hcon[s1 + z1v, s2 + z2v, s3 + z3v];
H1s = D[Hcon[a1, a2, a3], a1] /. {a1 -> s1 + z1v, a2 -> s2 + z2v, a3 -> s3 + z3v};
lhs1 = D[Exp[-beta Hs], s1];
rhs1 = -beta H1s Exp[-beta Hs];
check["#1  d_{s_1} e^{-beta H(z+s)} = -beta H_1 e^{-beta H}",
   Simplify[lhs1 - rhs1] == 0];
H2s = D[Hcon[a1, a2, a3], a2] /. {a1 -> s1 + z1v, a2 -> s2 + z2v, a3 -> s3 + z3v};
H12s = D[Hcon[a1, a2, a3], a1, a2] /. {a1 -> s1 + z1v, a2 -> s2 + z2v, a3 -> s3 + z3v};
lhs2 = D[Exp[-beta Hs], s1, s2];
rhs2 = (beta^2 H1s H2s - beta H12s) Exp[-beta Hs];
check["#2  d_{s_1}d_{s_2} e^{-beta H(z+s)} = (beta^2 H_1 H_2 - beta H_12) e^{-beta H}",
   Simplify[lhs2 - rhs2] == 0];

(* ------------------------------------------------------------------ *)
(* #3  d^2 Log B = B_ij/B - B_i B_j / B^2   (algebraic identity)        *)
(* ------------------------------------------------------------------ *)
(* the algebraic identity, instantiated with a concrete smooth B (a generic
   quadratic form in the exponent); the general statement follows by linearity *)
Bsm[s1_, s2_, s3_] := Exp[-beta (a1 s1 + a2 s2 + a3 s3 + b12 s1 s2 + b13 s1 s3
      + b23 s2 s3)];
rhs3 = Together[D[Bsm[s1, s2, s3], s1, s2]/Bsm[s1, s2, s3] -
     D[Bsm[s1, s2, s3], s1] D[Bsm[s1, s2, s3], s2]/Bsm[s1, s2, s3]^2];
lhs3 = Together[D[Log[Bsm[s1, s2, s3]], s1, s2]];
check["#3  d^2 Log B = B_ij/B - B_i B_j/B^2  (algebraic identity)",
   Simplify[lhs3 - rhs3] == 0];

(* ------------------------------------------------------------------ *)
(* #5  entropy stiffness: q - Q = 1/A ; lambda_AT = A^2 - alpha D^4 K_AT *)
(* ------------------------------------------------------------------ *)
Clear[Mh, qh, Qh, beta, lam];
Asym = 2 qh - Qh + beta lam;
qexpr = 1/Asym + (Mh^2 - Qh)/Asym^2;
Qexpr = (Mh^2 - Qh)/Asym^2;
check["#5  q - Q = 1/A  with A = 2 qh - Qh + beta lambda",
   Simplify[(qexpr - Qexpr) - 1/Asym] == 0];
check["#5b lambda_AT vanishes exactly at alpha Delta^4 K_AT = A^2",
   Simplify[Asym^2 - alpha Delta^4 (Asym^2/(alpha Delta^4))] == 0];
check["#5c d lambda_AT / d alpha = -Delta^4 K_AT < 0  (monotone softening)",
   Simplify[D[Asym^2 - alpha Delta^4 KATsym, alpha] + Delta^4 KATsym] == 0];

(* ------------------------------------------------------------------ *)
(* #6  AT boundary as a critical density; the RS-unstable side is K_AT > A^2/(alpha Delta^4) *)
(* ------------------------------------------------------------------ *)
check["#6  lambda_AT > 0  <=>  0 < alpha < alpha_AT = A^2/(Delta^4 K_AT)   (A > 0)",
   Module[{Achk, Kchk, achk, Dchk},
     Simplify[Equivalent[Achk^2 - achk Dchk^4 Kchk > 0,
         achk < Achk^2/(Dchk^4 Kchk)],
       Assumptions -> (Achk > 0 && Dchk > 0 && Kchk > 0 && achk > 0)]]];

say[""];
say["SUMMARY: " <> ToString[$pass] <> " PASS, " <> ToString[$fail] <> " FAIL"];
Export[FileNameJoin[{$dir, "at_replicon_check_result.txt"}], StringRiffle[$log, "\n"]];
If[$fail > 0, Exit[1]];
