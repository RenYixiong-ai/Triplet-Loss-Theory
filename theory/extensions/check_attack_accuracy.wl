ClearAll["Global`*"];

Print["Replica attack accuracy formula checks"];

(* 1. Gaussian perturbation variance replacement. *)
gaussianVarianceCheck =
  FullSimplify[
   Variance[
     TransformedDistribution[
      delta*Sqrt[q]*u + sigma*Sqrt[q]*eta,
      {u \[Distributed] NormalDistribution[0, 1],
       eta \[Distributed] NormalDistribution[0, 1]}]] ==
    q (delta^2 + sigma^2),
   q > 0 && delta > 0 && sigma >= 0];

Print["Gaussian variance replacement: ", gaussianVarianceCheck];

(* 2. Clean and Gaussian-noise accuracy formulas. *)
cleanAccuracyCheck =
  FullSimplify[
   Probability[kappa + delta u > 0,
     u \[Distributed] NormalDistribution[0, 1]] ==
    CDF[NormalDistribution[0, 1], kappa/delta],
   delta > 0 && Element[kappa, Reals]];

gaussianAccuracyCheck =
  FullSimplify[
   Probability[kappa + Sqrt[delta^2 + sigma^2] u > 0,
     u \[Distributed] NormalDistribution[0, 1]] ==
    CDF[NormalDistribution[0, 1],
     kappa/Sqrt[delta^2 + sigma^2]],
   delta > 0 && sigma > 0 && Element[kappa, Reals]];

erfcIdentityCheck =
  FullSimplify[
   CDF[NormalDistribution[0, 1], x] ==
    1/2 Erfc[-x/Sqrt[2]],
   Element[x, Reals]];

Print["Clean accuracy CDF form: ", cleanAccuracyCheck];
Print["Gaussian robust accuracy CDF form: ", gaussianAccuracyCheck];
Print["CDF-erfc identity: ", erfcIdentityCheck];

(* 3. FGSM sign-gradient shift.  A finite symbolic vector is enough to verify
   the identity w_i Sign[w_i]=Abs[w_i] used in the N-dimensional derivation. *)
fgsmShiftCheck =
  FullSimplify[
   Sum[w[i] Sign[w[i]], {i, 1, 4}] ==
    Sum[Abs[w[i]], {i, 1, 4}],
   Element[Array[w, 4], Reals]];

fgsmFiniteNFieldShiftCheck =
  FullSimplify[
   y*Sum[w[i]*(-y eps/4 Sign[w[i]]), {i, 1, 4}] ==
    -eps/4 Sum[Abs[w[i]], {i, 1, 4}],
   Element[Array[w, 4], Reals] && Element[eps, Reals] &&
    eps >= 0 && Element[y, Reals] && y^2 == 1];

fgsmAccuracyCheck =
  FullSimplify[
   Probability[kappa - eps gamma + delta u > 0,
     u \[Distributed] NormalDistribution[0, 1]] ==
    CDF[NormalDistribution[0, 1], (kappa - eps gamma)/delta],
   delta > 0 && eps >= 0 && gamma >= 0 && Element[kappa, Reals]];

Print["FGSM sign times weight equals absolute weight: ", fgsmShiftCheck];
Print["FGSM finite-N signed-field shift: ", fgsmFiniteNFieldShiftCheck];
Print["FGSM robust accuracy CDF form: ", fgsmAccuracyCheck];

(* 4. Absolute first moment of the RS single-site Gaussian weight measure. *)
absNormalFormula =
  Assuming[s > 0 && Element[mu, Reals],
   FullSimplify[
    Expectation[Abs[x], x \[Distributed] NormalDistribution[mu, s]] ==
     s Sqrt[2/Pi] Exp[-mu^2/(2 s^2)] +
      mu Erf[mu/(Sqrt[2] s)]]];

Print["Normal absolute first moment formula: ", absNormalFormula];

r1FromRSSecondMomentCheck =
  Assuming[q > m0^2 && Element[m0, Reals],
   FullSimplify[
    Expectation[Abs[x],
      x \[Distributed] NormalDistribution[m0, Sqrt[q - m0^2]]] ==
     Sqrt[q - m0^2] Sqrt[2/Pi] Exp[-m0^2/(2 (q - m0^2))] +
      m0 Erf[m0/Sqrt[2 (q - m0^2)]]]];

gammaBoundCheck =
  Assuming[q > 0 && r1 >= 0,
   FullSimplify[(r1/Sqrt[q] <= 1) \[Equivalent]
     r1^2 <= q]];

Print["RS R1 from mean and second moment: ", r1FromRSSecondMomentCheck];
Print["Gamma1 bound equivalent to Cauchy form: ", gammaBoundCheck];

allChecks = And @@ {
    gaussianVarianceCheck,
    cleanAccuracyCheck,
    gaussianAccuracyCheck,
    erfcIdentityCheck,
    fgsmShiftCheck,
    fgsmFiniteNFieldShiftCheck,
    fgsmAccuracyCheck,
    absNormalFormula,
    r1FromRSSecondMomentCheck,
    gammaBoundCheck
    };

Print["All attack accuracy checks passed: ", allChecks];

If[! TrueQ[allChecks], Exit[1]];
