ClearAll["Global`*"];

$Assumptions = tau > 0 && Aden > 0;

checkExpr[name_, expr_] := Module[{res},
  Print["checking ", name, "..."];
  res = TimeConstrained[Quiet[Check[TrueQ[Simplify[expr]], $Failed]], 10, "timeout"];
  Print[name, ": ", res];
  name -> res
  ];

(* Local Hamiltonian derivatives. *)
g = (Tanh[z1] - Tanh[z3])^2 - (Tanh[z1] - Tanh[z2])^2 + dF;

t1 = Tanh[z1];
t2 = Tanh[z2];
t3 = Tanh[z3];
s1 = 1 - t1^2;
s2 = 1 - t2^2;
s3 = 1 - t3^2;
Lam = 1/(1 + Exp[-g/tau]);
phi[x_] := tau*Log[1 + Exp[x/tau]];

g1Expected = 2*(t2 - t3)*s1;
g2Expected = 2*(t1 - t2)*s2;
g3Expected = 2*(t3 - t1)*s3;

g11Expected = -4*t1*(t2 - t3)*s1;
g22Expected = -2*s2^2 - 4*t2*(t1 - t2)*s2;
g33Expected = 2*s3^2 - 4*t3*(t3 - t1)*s3;

h1Expected = Lam*g1Expected;
h2Expected = Lam*g2Expected;
h3Expected = Lam*g3Expected;

h11Expected = Lam*(1 - Lam)*g1Expected^2/tau + Lam*g11Expected;
h22Expected = Lam*(1 - Lam)*g2Expected^2/tau + Lam*g22Expected;
h33Expected = Lam*(1 - Lam)*g3Expected^2/tau + Lam*g33Expected;

h11Explicit = 4*Lam*(1 - Lam)*(t2 - t3)^2*s1^2/tau -
   4*Lam*t1*(t2 - t3)*s1;
h22Explicit = 4*Lam*(1 - Lam)*(t1 - t2)^2*s2^2/tau -
   2*Lam*s2^2 - 4*Lam*t2*(t1 - t2)*s2;
h33Explicit = 4*Lam*(1 - Lam)*(t3 - t1)^2*s3^2/tau +
   2*Lam*s3^2 - 4*Lam*t3*(t3 - t1)*s3;

(* Entropy term and conjugate-variable stationarity. *)
Aden = 2*qh - Qh + beta*lambdaReg;
psiS = 1/2*Log[2*Pi/Aden] + (Mh^2 - Qh)/(2*Aden);
freeHatPart = -Mh*M + qh*q - Qh*Q/2 + psiS;

dMhExpected = -M + Mh/Aden;
dqhExpected = q - 1/Aden - (Mh^2 - Qh)/Aden^2;
dQhExpected = -Q/2 + (Mh^2 - Qh)/(2*Aden^2);

(* Distance identities after using A2 == -A1 in distribution. *)
dPlusMoment = Expand[nuA + nuA - 2*muA^2];
dMinusMoment = Expand[nuA + nuA - 2*muA*(-muA)];

(* Replica-limit checks for the derivation of Eqs. (24)--(26). *)
macroRS = -n*Mh*M + n*qh*q + n*(n - 1)*Qh*Q/2;
macroLimitExpected = -Mh*M + qh*q - Qh*Q/2;

entropyFMoment = 1/2*Log[2*Pi/Aden] + (Mh^2 + (-Qh)*z2Moment)/(2*Aden);
entropyHSMoment = entropyFMoment /. z2Moment -> 1;
entropyReplicaLimit = Limit[Log[1 + n*psiS]/n, n -> 0];

energyReplicaLimit = Limit[Log[1 + n*energyScalar]/n, n -> 0];

checks = Association[
   checkExpr["softplus prime", D[phi[x], x] == 1/(1 + Exp[-x/tau])],
   checkExpr["softplus second",
     D[phi[x], {x, 2}] ==
      (1/(1 + Exp[-x/tau]))*(1 - 1/(1 + Exp[-x/tau]))/tau
     ],
   checkExpr["g1", D[g, z1] == g1Expected],
   checkExpr["g2", D[g, z2] == g2Expected],
   checkExpr["g3", D[g, z3] == g3Expected],
   checkExpr["g11", D[g, {z1, 2}] == g11Expected],
   checkExpr["g22", D[g, {z2, 2}] == g22Expected],
   checkExpr["g33", D[g, {z3, 2}] == g33Expected],
   checkExpr["H1 explicit", h1Expected == 2*Lam*(t2 - t3)*s1],
   checkExpr["H2 explicit", h2Expected == 2*Lam*(t1 - t2)*s2],
   checkExpr["H3 explicit", h3Expected == 2*Lam*(t3 - t1)*s3],
   checkExpr["H11 explicit", Expand[h11Expected - h11Explicit] == 0],
   checkExpr["H22 explicit", Expand[h22Expected - h22Explicit] == 0],
   checkExpr["H33 explicit", Expand[h33Expected - h33Explicit] == 0],
   checkExpr["entropy dMh", D[freeHatPart, Mh] == dMhExpected],
   checkExpr["entropy dqh", D[freeHatPart, qh] == dqhExpected],
   checkExpr["entropy dQh", D[freeHatPart, Qh] == dQhExpected],
   checkExpr["Dplus moment", dPlusMoment == 2*(nuA - muA^2)],
   checkExpr["Dminus moment", dMinusMoment == 2*(nuA + muA^2)],
   checkExpr["macro RS n limit", Limit[macroRS/n, n -> 0] == macroLimitExpected],
   checkExpr["entropy HS z moment", entropyHSMoment == psiS],
   checkExpr["entropy replica n limit", entropyReplicaLimit == psiS],
   checkExpr["energy replica n limit", energyReplicaLimit == energyScalar]
   ];

Print["Supplement symbolic checks:"];
KeyValueMap[Print[#1, ": ", #2] &, checks];

If[And @@ (TrueQ /@ Values[checks]),
  Print["All checks passed."];
  Exit[0],
  Print["Failed checks: ", Keys[Select[checks, ! TrueQ[#] &]]];
  Exit[1]
  ];
