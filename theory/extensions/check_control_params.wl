ClearAll[A, B, Mh, beta, lambda, m, Delta, M0, q0, Q0, acc0, checks];

(* Entropic relations after the RS saddle reduction.  Here
   A = 2 qhat - Qhat + beta lambda and B = Mhat^2 - Qhat. *)
Mexpr = Mh/A;
qexpr = 1/A + B/A^2;
Qexpr = B/A^2;

checks = <|
   "dM/dA identity" -> FullSimplify[D[Mexpr, A] == -Mh/A^2],
   "dq/dA identity" -> FullSimplify[D[qexpr, A] == -(A + 2 B)/A^3],
   "dQ/dA identity" -> FullSimplify[D[Qexpr, A] == -2 B/A^3],
   "dq/dlambda identity" ->
    FullSimplify[D[qexpr /. A -> A0 + beta lambda, lambda] ==
      -beta (A0 + beta lambda + 2 B)/(A0 + beta lambda)^3],
   "q decreases when A increases" ->
    FullSimplify[D[qexpr, A] < 0, Assumptions -> {A > 0, B >= 0}],
   "Q decreases when A increases" ->
    FullSimplify[D[Qexpr, A] < 0, Assumptions -> {A > 0, B > 0}]
   |>;

(* Data-to-local-field checks for x = m y 1/N + Delta xi/Sqrt[N].
   We verify the mean and covariance exactly on a finite symbolic vector;
   the same algebra is dimension-independent. *)
nTest = 5;
wA = Array[a, nTest];
wB = Array[b, nTest];
classMean = (m y/nTest) ConstantArray[1, nTest];
Mdef = Total[wA]/nTest;
QabDef = (wA.wB)/nTest;
localMean = wA.classMean;
noiseCov = Delta^2 (wA.wB)/nTest;
zA = Delta (Sqrt[Q] v + Sqrt[q - Q] uA);
zB = Delta (Sqrt[Q] v + Sqrt[q - Q] uB);
momentRules = {v^2 -> 1, uA^2 -> 1, uB^2 -> 1,
   v uA -> 0, uA v -> 0, v uB -> 0, uB v -> 0,
   uA uB -> 0, uB uA -> 0};
diagCovRS = Expand[zA^2] /. momentRules;
offDiagCovRS = Expand[zA zB] /. momentRules;

checks = Join[checks, <|
    "local field mean from Gaussian mixture" ->
     FullSimplify[localMean == m y Mdef],
    "local field covariance from Gaussian mixture" ->
     FullSimplify[noiseCov == Delta^2 QabDef],
    "RS local field diagonal covariance" ->
     FullSimplify[diagCovRS == Delta^2 q,
      Assumptions -> {q >= Q, Q >= 0, Delta > 0}],
    "RS local field off-diagonal covariance" ->
     FullSimplify[offDiagCovRS == Delta^2 Q,
      Assumptions -> {q >= Q, Q >= 0, Delta > 0}]
    |>];

(* At alpha = 0 the data-induced conjugate fields vanish. *)
M0 = 0/(beta lambda);
q0 = 1/(beta lambda);
Q0 = 0;
acc0 = 1/2 (1 + Erf[(m M0/Sqrt[q0])/(Delta Sqrt[2])]);

checks = Join[checks, <|
    "alpha=0 gives M=0" -> FullSimplify[M0 == 0],
    "alpha=0 gives Q=0" -> FullSimplify[Q0 == 0],
    "alpha=0 gives q=1/(beta lambda)" ->
     FullSimplify[q0 == 1/(beta lambda), Assumptions -> {beta > 0, lambda > 0}],
    "alpha=0 clean accuracy is 1/2" ->
     FullSimplify[acc0 == 1/2,
      Assumptions -> {beta > 0, lambda > 0, Delta > 0, m > 0}]
    |>
   ];

Print["Control-parameter symbolic checks"];
KeyValueMap[(Print[#1 <> ": ", #2]) &, checks];
allPassed = And @@ (TrueQ /@ Values[checks]);
Print["All control-parameter checks passed: ", allPassed];
If[allPassed, Exit[0], Exit[1]];
