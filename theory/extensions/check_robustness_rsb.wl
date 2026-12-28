ClearAll["Global`*"];

$Assumptions =
  tau > 0 && beta > 0 && q > 0 && Delta > 0 && sigma >= 0 &&
   sigma2 >= 0 && kappa > 0 && A > 0 && alpha > 0 && chi >= 0 &&
   b > 0 && c > 0 && epsAdv >= 0 && gammaAdv > 0 &&
   gammaAdv <= 1 && r1 > 0 && gradNorm1 > 0 && stdG > 0 &&
   gClean < 0 && DeltaEff > 0 && sLeg > 0 && nObs > 0 &&
   sp2 >= 0 && sm2 >= 0 && aHigh > aLow && lamLow*lamHigh < 0 &&
   q0 >= 0 && q1 >= q0 && q >= q1 && xPar > 0 && xPar <= 1;

checkExpr[name_, expr_] := Module[{res},
   Print["checking ", name, "..."];
   res = TimeConstrained[
     Quiet[Check[TrueQ[FullSimplify[expr]], $Failed]], 20, "timeout"];
   Print[name, ": ", res];
   name -> res
   ];

checkNumeric[name_, expr_] := Module[{res},
   Print["checking ", name, "..."];
   res = TimeConstrained[Quiet[Check[TrueQ[Chop[N[expr]]], $Failed]], 20,
      "timeout"];
   Print[name, ": ", res];
   name -> res
   ];

ensureDir[path_] := If[! DirectoryQ[path], CreateDirectory[path]];
ensureDir["fig"];

(* Gaussian input-noise covariance.  A noisy input is
   x + eps, eps_k = sigma zeta_k/Sqrt[N].  In the local field,
   the clean sample fluctuation Delta xi and the injected noise
   sigma zeta are independent Gaussians. *)
cleanPlusInjectedVariance =
  Expand[Delta^2*Exi2 + 2*Delta*sigma*ExiEta + sigma^2*Eeta2] /.
   {Exi2 -> 1, Eeta2 -> 1, ExiEta -> 0};
DeltaEff2 = Delta^2 + sigma^2;
replicaCovariance = (Delta^2 + sigma^2)*Qab;

(* Robust classification error under Gaussian input noise. *)
robustError[s2_] := 1/2*Erfc[kappa/Sqrt[2*(Delta^2 + s2)]];
robustErrorDerivativeExpected =
  kappa*Exp[-kappa^2/(2*(Delta^2 + sigma2))]/
   (2*Sqrt[2*Pi]*(Delta^2 + sigma2)^(3/2));
robustErrorSmallNoise =
  Normal[Series[robustError[sigma2], {sigma2, 0, 1}]];
standardizedNoisyField =
  FullSimplify[(mSig + DeltaEff*Sqrt[q]*u - mSig)/(DeltaEff*Sqrt[q])];
robustErrorErfcIdentity =
  FullSimplify[
   CDF[NormalDistribution[0, 1], -kappa/Sqrt[Delta^2 + sigma2]] ==
    1/2*Erfc[kappa/Sqrt[2*(Delta^2 + sigma2)]]];

(* Embedding stability for f(x)=Tanh[w.x].
   If delta z = eps eta and E eta^2=1, then
   E[(Tanh[z+delta z]-Tanh[z])^2] = eps^2 Sech[z]^4 + O(eps^4). *)
embeddingNoiseSeries =
  Normal[Series[(Tanh[z + eps*eta] - Tanh[z])^2, {eps, 0, 2}]] /.
   {eta -> 0, eta^2 -> 1};
sechFourthDerivative = D[Sech[x]^4, x];
sechFourthDerivativeExpected = -4*Sech[x]^4*Tanh[x];

(* Triplet-loss small-noise expansion.  For independent local-field
   perturbations z_i -> z_i + eps eta_i, only the diagonal Hessian
   survives after Gaussian averaging.  The check is made for a generic
   second-order Taylor polynomial, while the explicit triplet Hessian
   is checked separately. *)
hTaylor =
  h0 + h1*z1 + h2*z2 + h3*z3 + 1/2*h11*z1^2 + 1/2*h22*z2^2 +
   1/2*h33*z3^2 + h12*z1*z2 + h13*z1*z3 + h23*z2*z3;
hNoisy =
  hTaylor /. {z1 -> z1 + eps*eta1, z2 -> z2 + eps*eta2,
    z3 -> z3 + eps*eta3};
hNoisyAverage =
  Expand[Normal[Series[hNoisy, {eps, 0, 2}]]] /.
   {eta1 -> 0, eta2 -> 0, eta3 -> 0, eta1^2 -> 1, eta2^2 -> 1,
    eta3^2 -> 1, eta1*eta2 -> 0, eta1*eta3 -> 0,
    eta2*eta3 -> 0};
hNoisyExpected = hTaylor + eps^2/2*(h11 + h22 + h33);

g =
  (Tanh[z1] - Tanh[z3])^2 - (Tanh[z1] - Tanh[z2])^2 + dF;
t1 = Tanh[z1]; t2 = Tanh[z2]; t3 = Tanh[z3];
s1 = 1 - t1^2; s2 = 1 - t2^2; s3 = 1 - t3^2;
Lam = 1/(1 + Exp[-g/tau]);
g1Expected = 2*(t2 - t3)*s1;
g2Expected = 2*(t1 - t2)*s2;
g3Expected = 2*(t3 - t1)*s3;
g11Expected = -4*t1*(t2 - t3)*s1;
g22Expected = -2*s2^2 - 4*t2*(t1 - t2)*s2;
g33Expected = 2*s3^2 - 4*t3*(t3 - t1)*s3;
tripletHessianTrace =
  Lam*(g11Expected + g22Expected + g33Expected) +
   Lam*(1 - Lam)/tau*(g1Expected^2 + g2Expected^2 + g3Expected^2);
chainRuleTrace =
  Sum[D[pp[gg[z1, z2, z3]], {zz, 2}], {zz, {z1, z2, z3}}];
chainRuleTraceExpected =
  Derivative[2][pp][gg[z1, z2, z3]]*
    (Derivative[1, 0, 0][gg][z1, z2, z3]^2 +
      Derivative[0, 1, 0][gg][z1, z2, z3]^2 +
      Derivative[0, 0, 1][gg][z1, z2, z3]^2) +
   Derivative[1][pp][gg[z1, z2, z3]]*
    (Derivative[2, 0, 0][gg][z1, z2, z3] +
      Derivative[0, 2, 0][gg][z1, z2, z3] +
      Derivative[0, 0, 2][gg][z1, z2, z3]);

(* RS entropy identity used in the AT discussion. *)
qExpr = 1/A + (Mh^2 - Qh)/A^2;
QExpr = (Mh^2 - Qh)/A^2;

(* Local susceptibility entering the AT replicon diagnostic.
   Check it on a two-state toy integral B(s)=sum_r exp[-beta H_r(s)]. *)
HA =
  hA + a1*sA1 + a2*sA2 + 1/2*a11*sA1^2 + 1/2*a22*sA2^2 +
   a12*sA1*sA2;
HB =
  hB + b1*sA1 + b2*sA2 + 1/2*b11*sA1^2 + 1/2*b22*sA2^2 +
   b12*sA1*sA2;
Btoy = Exp[-beta*HA] + Exp[-beta*HB];
C11Toy = D[Log[Btoy], {sA1, 2}] /. {sA1 -> 0, sA2 -> 0};
C12Toy = D[D[Log[Btoy], sA1], sA2] /. {sA1 -> 0, sA2 -> 0};
Ztoy = Exp[-beta*hA] + Exp[-beta*hB];
avg[xA_, xB_] := (Exp[-beta*hA]*xA + Exp[-beta*hB]*xB)/Ztoy;
C11Expected =
  beta^2*(avg[a1^2, b1^2] - avg[a1, b1]^2) -
   beta*avg[a11, b11];
C12Expected =
  beta^2*(avg[a1*a2, b1*b2] - avg[a1, b1]*avg[a2, b2]) -
   beta*avg[a12, b12];
CmatToy = {{c11, c12, c13}, {c12, c22, c23}, {c13, c23, c33}};
katFrobeniusExpected =
  c11^2 + c22^2 + c33^2 + 2*(c12^2 + c13^2 + c23^2);

lambdaAT[Aval_, alphaval_, deltaEff_, chival_] :=
  Aval^2 - alphaval*deltaEff^4*chival;
lambdaATStiffnessForm = A^2 - alpha*DeltaEff^4*kATsym;
lambdaATNormalizedForm = 1 - alpha*DeltaEff^4*kATsym/A^2;
covariancePerturbationPower =
  FullSimplify[((DeltaEff^2*dQ1)*(DeltaEff^2*dQ2))/(dQ1*dQ2)];

(* FGSM-like adversarial perturbation.
   The componentwise perturbation is scaled as epsAdv/N so that the
   local-field shift remains O(1) in the high-dimensional scaling. *)
fgsmAccuracy =
  CDF[NormalDistribution[0, 1], (kappa - epsAdv*gammaAdv)/Delta];
fgsmAccuracyErfc =
  1/2*Erfc[(epsAdv*gammaAdv - kappa)/(Sqrt[2]*Delta)];
fgsmAccuracyDerivativeExpected =
  -gammaAdv*Exp[-(kappa - epsAdv*gammaAdv)^2/(2*Delta^2)]/
   (Sqrt[2*Pi]*Delta);
fgsmCritical = kappa/gammaAdv;
classificationShift =
  FullSimplify[(mSig - epsAdv*r1 + Delta*Sqrt[q]*u)/Sqrt[q] ==
    kappa - epsAdv*gammaAdv + Delta*u /. {mSig -> kappa*Sqrt[q],
     r1 -> gammaAdv*Sqrt[q]}];
signAbsIdentity =
  FullSimplify[p1*Sign[p1] + p2*Sign[p2] + p3*Sign[p3] ==
    Abs[p1] + Abs[p2] + Abs[p3],
   Element[{p1, p2, p3}, Reals]];
fgsmTripletThreshold =
  FullSimplify[
   gClean + epsAdv*r1*gradNorm1 > 0 \[Equivalent]
    epsAdv > -gClean/(r1*gradNorm1)];
gaussianViolationIdentity =
  FullSimplify[
   1 - CDF[NormalDistribution[0, stdG], -gClean] ==
    CDF[NormalDistribution[0, 1], gClean/stdG]];

(* RFOT Landau diagnostic for a discontinuous 1RSB-overlap jump. *)
Vrfot[r_, aa_, bb_, cc_] := aa*r^2/2 - bb*r^3/3 + cc*r^4/4;
rJump = 2*b/(3*c);
aCoexist = 2*b^2/(9*c);
aSpinodal = b^2/(4*c);

(* Bounded scalar tanh embedding.  Since f(x)=tanh(w.x) lies in [-1,1],
   every squared pair distance is at most 4.  A triplet margin larger than
   4 is therefore unsatisfiable even if the positive distance is zero. *)
tanhDistanceBound =
  FullSimplify[(Tanh[za] - Tanh[zb])^2 <= 4,
   Element[{za, zb}, Reals]];
largeMarginViolation =
  FullSimplify[dpos - dneg + dF > 0,
   dpos >= 0 && 0 <= dneg <= 4 && dF > 4];

(* Complexity Legendre identity used in the RFOT discussion. *)
sigmaModel[phi_] := sigma0 - (phi - phi0)^2/(2 sLeg^2);
phiStationary[x_] := phi0 + x sLeg^2;
Ymodel[x_] := sigmaModel[phiStationary[x]] + x phiStationary[x];
complexityLegendre =
  FullSimplify[
   Ymodel[x] - x D[Ymodel[x], x] == sigmaModel[phiStationary[x]]];

(* Observable definitions used in the neural-network comparison.  These
   checks verify that the quantities exported by train_triplet_gaussian.py
   are the empirical versions of the RS order parameters and distances. *)
empiricalM = Sum[ww[i], {i, 1, nObs}]/nObs;
empiricalQ = Sum[ww[i]^2, {i, 1, nObs}]/nObs;
empiricalReplicaQ = Sum[ww[i]*vv[i], {i, 1, nObs}]/nObs;
sameClassDistanceAverage =
  1/2*((2 sp2) + (2 sm2));
crossClassDistanceAverage =
  sp2 + sm2 + (muPlus - muMinus)^2;
linearATRoot =
  aLow - lamLow*(aHigh - aLow)/(lamHigh - lamLow);
linearATValueAtRoot =
  lamLow + (lamHigh - lamLow)*(linearATRoot - aLow)/(aHigh - aLow);

(* 1RSB field decomposition.  The three Gaussian layers should produce
   variance q, same-block covariance q1, and cross-block covariance q0. *)
gaussianVars1RSB = {vShared, rBlock, rOther, uA, uB, uC};
gaussianCrossRules1RSB =
  Thread[Times @@@ Subsets[gaussianVars1RSB, {2}] -> 0];
gaussianSquareRules1RSB = Thread[gaussianVars1RSB^2 -> 1];
gaussianMeanRules1RSB = Thread[gaussianVars1RSB -> 0];
gaussianAverage1RSB[expr_] :=
  Expand[expr] /. gaussianCrossRules1RSB /. gaussianSquareRules1RSB /.
   gaussianMeanRules1RSB;
fieldA1RSB =
  Sqrt[q0] vShared + Sqrt[q1 - q0] rBlock + Sqrt[q - q1] uA;
fieldSameBlock1RSB =
  Sqrt[q0] vShared + Sqrt[q1 - q0] rBlock + Sqrt[q - q1] uB;
fieldDifferentBlock1RSB =
  Sqrt[q0] vShared + Sqrt[q1 - q0] rOther + Sqrt[q - q1] uC;
fieldVariance1RSB = gaussianAverage1RSB[fieldA1RSB^2];
fieldSameBlockCov1RSB =
  gaussianAverage1RSB[fieldA1RSB*fieldSameBlock1RSB];
fieldDifferentBlockCov1RSB =
  gaussianAverage1RSB[fieldA1RSB*fieldDifferentBlock1RSB];
fieldRSLimitMiddleLayer = q1 - q0 /. {q1 -> Q, q0 -> Q};

(* 1RSB ordered-pair combinatorics and the macro conjugate term in the
   convention used by robustness_rsb_report.tex. *)
sameBlockOrderedPairs = (nRep/xPar)*xPar*(xPar - 1);
differentBlockOrderedPairs = nRep*(nRep - 1) - sameBlockOrderedPairs;
sameBlockCoeffNto0 = Limit[sameBlockOrderedPairs/nRep, nRep -> 0];
differentBlockCoeffNto0 =
  Limit[differentBlockOrderedPairs/nRep, nRep -> 0];
macroQTerm1RSB =
  1/2*((xPar - 1)*Qh1*q1 - xPar*Qh0*q0);
macroQTermRSLimit =
  macroQTerm1RSB /. {xPar -> 1, q1 -> Q, q0 -> Q, Qh1 -> Qh,
    Qh0 -> Qh};

(* Finite four-replica check of the 1RSB quadratic identity used in the
   entropy Hubbard-Stratonovich step. *)
wList1RSB = {w11, w12, w21, w22};
blockId1RSB = {1, 1, 2, 2};
lhsQuadratic1RSB =
  Sum[If[i == j, 0,
    If[blockId1RSB[[i]] == blockId1RSB[[j]], Qh1, Qh0]*
     wList1RSB[[i]]*wList1RSB[[j]]], {i, 1, 4}, {j, 1, 4}];
Wtotal1RSB = Total[wList1RSB];
Wblocks1RSB = {w11 + w12, w21 + w22};
rhsQuadratic1RSB =
  Qh0*Wtotal1RSB^2 + (Qh1 - Qh0)*Total[Wblocks1RSB^2] -
   Qh1*Total[wList1RSB^2];

(* n -> 0 expansion of a normalized toy sample average:
   E exp[n ell/x] gives (1/x) E ell in (1/n) log. *)
toyEnergyExpansion1RSB =
  Limit[
    Log[pToy*Exp[nRep*ell1/xPar] +
       (1 - pToy)*Exp[nRep*ell2/xPar]]/nRep, nRep -> 0] -
   (pToy*ell1 + (1 - pToy)*ell2)/xPar;
A1RSB = 2 qh - Qh1 + beta*lambda;

checks = Association[
   checkExpr["Gaussian variance replacement",
    cleanPlusInjectedVariance == DeltaEff2],
   checkExpr["replica covariance replacement",
    replicaCovariance == DeltaEff2*Qab],
   checkExpr["robust error derivative",
    D[robustError[sigma2], sigma2] == robustErrorDerivativeExpected],
   checkExpr["robust error small-noise expansion",
    robustErrorSmallNoise ==
     robustError[0] + sigma2*(robustErrorDerivativeExpected /. sigma2 -> 0)],
   checkExpr["standardized noisy field",
    standardizedNoisyField == u],
   checkExpr["robust error erfc identity",
    robustErrorErfcIdentity],
   checkExpr["embedding noise Taylor coefficient",
    embeddingNoiseSeries == eps^2*Sech[z]^4],
   checkExpr["sech fourth derivative",
    sechFourthDerivative == sechFourthDerivativeExpected],
   checkExpr["generic noisy loss Taylor average",
    hNoisyAverage == hNoisyExpected],
   checkExpr["triplet g1 derivative", D[g, z1] == g1Expected],
   checkExpr["triplet g2 derivative", D[g, z2] == g2Expected],
   checkExpr["triplet g3 derivative", D[g, z3] == g3Expected],
   checkExpr["triplet g11 derivative", D[g, {z1, 2}] == g11Expected],
   checkExpr["triplet g22 derivative", D[g, {z2, 2}] == g22Expected],
   checkExpr["triplet g33 derivative", D[g, {z3, 2}] == g33Expected],
   checkExpr["generic Hessian trace chain rule",
    chainRuleTrace == chainRuleTraceExpected],
   checkExpr["RS susceptibility q minus Q",
    qExpr - QExpr == 1/A],
   checkExpr["AT local C11 identity", C11Toy == C11Expected],
   checkExpr["AT local C12 identity", C12Toy == C12Expected],
   checkExpr["KAT Frobenius trace identity",
    Tr[CmatToy.CmatToy] == katFrobeniusExpected],
   checkExpr["AT normalized and stiffness forms equivalent",
    lambdaATStiffnessForm/A^2 == lambdaATNormalizedForm],
   checkExpr["AT covariance perturbation gives DeltaEff fourth power",
    covariancePerturbationPower == DeltaEff^4],
   checkExpr["FGSM accuracy erfc identity",
    fgsmAccuracy == fgsmAccuracyErfc],
   checkExpr["FGSM accuracy derivative",
    D[fgsmAccuracy, epsAdv] == fgsmAccuracyDerivativeExpected],
   checkExpr["FGSM critical half accuracy",
    (fgsmAccuracy /. epsAdv -> fgsmCritical) == 1/2],
   checkExpr["FGSM classification field shift",
    classificationShift],
   checkExpr["sign times gradient equals abs",
    signAbsIdentity],
   checkExpr["FGSM triplet threshold",
    fgsmTripletThreshold],
   checkExpr["Gaussian violation identity",
    gaussianViolationIdentity],
   checkExpr["RFOT coexistence stationarity",
    (D[Vrfot[r, a, b, c], r] /. {r -> rJump, a -> aCoexist}) == 0],
   checkExpr["RFOT equal potential",
    (Vrfot[r, a, b, c] /. {r -> rJump, a -> aCoexist}) == 0],
   checkExpr["RFOT spinodal discriminant",
    (Discriminant[a - b*r + c*r^2, r] /. {a -> aSpinodal}) == 0],
   checkExpr["tanh embedding squared distance bound",
    tanhDistanceBound],
   checkExpr["large dF triplet margin unsatisfiable",
    largeMarginViolation],
   checkExpr["RFOT complexity Legendre identity",
    complexityLegendre],
   checkExpr["empirical M order parameter definition",
    empiricalM == Sum[ww[i], {i, 1, nObs}]/nObs],
   checkExpr["empirical q order parameter definition",
    empiricalQ == Sum[ww[i]^2, {i, 1, nObs}]/nObs],
   checkExpr["empirical replica overlap definition",
    empiricalReplicaQ == Sum[ww[i]*vv[i], {i, 1, nObs}]/nObs],
   checkExpr["empirical Dplus2 class-average identity",
    sameClassDistanceAverage == sp2 + sm2],
   checkExpr["empirical Dminus2 class-average identity",
    crossClassDistanceAverage == sp2 + sm2 + (muPlus - muMinus)^2],
   checkExpr["linear AT interpolation gives zero",
    linearATValueAtRoot == 0],
   checkExpr["1RSB field variance gives q",
    fieldVariance1RSB == q],
   checkExpr["1RSB same-block covariance gives q1",
    fieldSameBlockCov1RSB == q1],
   checkExpr["1RSB cross-block covariance gives q0",
    fieldDifferentBlockCov1RSB == q0],
   checkExpr["1RSB RS limit removes block layer",
    fieldRSLimitMiddleLayer == 0],
   checkExpr["1RSB same-block ordered-pair coefficient",
    sameBlockCoeffNto0 == xPar - 1],
   checkExpr["1RSB cross-block ordered-pair coefficient",
    differentBlockCoeffNto0 == -xPar],
   checkExpr["1RSB macro term RS limit",
    macroQTermRSLimit == -Qh*Q/2],
   checkExpr["1RSB entropy quadratic identity",
    Expand[lhsQuadratic1RSB - rhsQuadratic1RSB] == 0],
   checkExpr["1RSB energy n-to-zero expansion",
    toyEnergyExpansion1RSB == 0],
   checkExpr["1RSB A1 RS limit",
    (A1RSB /. Qh1 -> Qh) == 2 qh - Qh + beta*lambda]
   ];

Print["Robustness and RSB symbolic checks:"];
KeyValueMap[Print[#1, ": ", #2] &, checks];

If[! And @@ (TrueQ /@ Values[checks]),
  Print["Failed checks: ", Keys[Select[checks, ! TrueQ[#] &]]];
  Exit[1]
  ];

robustErrorPlot =
  Plot[
   Evaluate[Table[1/2*Erfc[k/Sqrt[2*(0.6^2 + sig^2)]],
     {k, {0.6, 1.0, 1.5}}]],
   {sig, 0, 1.5},
   PlotRange -> All,
   PlotLegends -> Placed[{"kappa=0.6", "kappa=1.0", "kappa=1.5"}, Below],
   Frame -> True,
   FrameLabel -> {"injected noise sigma", "robust classification error"},
   PlotTheme -> "Scientific",
   ImageSize -> 420
   ];
Export["fig/robust_error_noise.pdf", robustErrorPlot];

sens[mu_?NumericQ, del_?NumericQ] :=
  NIntegrate[Exp[-u^2/2]/Sqrt[2*Pi]*Sech[mu + del*u]^4,
   {u, -Infinity, Infinity},
   Method -> "GlobalAdaptive",
   MaxRecursion -> 20,
   WorkingPrecision -> MachinePrecision
   ];
embeddingSensitivityPlot =
  Plot[
   Evaluate[Table[sens[mu, del], {mu, {0.4, 1.0, 1.6}}]],
   {del, 0.05, 1.5},
   PlotRange -> All,
   PlotLegends -> Placed[{"mM=0.4", "mM=1.0", "mM=1.6"}, Below],
   Frame -> True,
   FrameLabel -> {"Delta", "E[sech^4(mM+Delta u)]"},
   PlotTheme -> "Scientific",
   ImageSize -> 420
   ];
Export["fig/noise_embedding_sensitivity.pdf", embeddingSensitivityPlot];

atPlot =
  Plot[
   Evaluate[Table[lambdaAT[1.0, al, de, 0.8], {de, {0.5, 0.8, 1.1}}]],
   {al, 0, 8},
   PlotRange -> {-2.5, 1.2},
   PlotLegends -> Placed[{"Delta_eff=0.5", "Delta_eff=0.8",
      "Delta_eff=1.1"}, Below],
   Epilog -> {Dashed, Gray, Line[{{0, 0}, {8, 0}}]},
   Frame -> True,
   FrameLabel -> {"sample density alpha", "AT replicon lambda_AT"},
   PlotTheme -> "Scientific",
   ImageSize -> 420
   ];
Export["fig/at_stability_schematic.pdf", atPlot];

rfotPlot =
  Plot[
   Evaluate[Table[Vrfot[r, aa, 1, 1], {aa, {0.28, 2/9, 0.18}}]],
   {r, 0, 1.25},
   PlotRange -> {-0.025, 0.08},
   PlotLegends -> Placed[{"a=0.28 stable RS", "a=2/9 coexistence",
      "a=0.18 1RSB favored"}, Below],
   Frame -> True,
   FrameLabel -> {"1RSB overlap jump r", "Landau potential V(r)"},
   PlotTheme -> "Scientific",
   ImageSize -> 420
   ];
Export["fig/rfot_landau_potential.pdf", rfotPlot];

Print["Exported figures:"];
Print["fig/robust_error_noise.pdf"];
Print["fig/noise_embedding_sensitivity.pdf"];
Print["fig/at_stability_schematic.pdf"];
Print["fig/rfot_landau_potential.pdf"];
Print["All robustness/RSB checks passed."];
Exit[0];
