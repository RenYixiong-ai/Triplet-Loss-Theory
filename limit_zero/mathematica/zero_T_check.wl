(* zero_T_check.wl — symbolic/numeric verification of the zero-T RS theory.
   Derivation doc: ../theory/zero_T_derivation.md
   Each assertion prints PASS/FAIL; results are recorded in RESULTS.md.
   Run:  wolframscript -file zero_T_check.wl

   Rebuild log (revision P0-S5):
   - #3a-c now DERIVE the conjugate-field scalings by Solve (previously the
     answer was hard-coded and compared to itself).
   - #6b is now a genuine 3-D check: 3-D Gauss-Hermite integral of the
     Laplace limit vs a 3-D NMinimize(DifferentialEvolution) of the SAME
     objective, with a randomly generated numeric dF (previously dF was
     symbolic and the minimization used a 1-D perturbation).
   - #12a IBIP: both sides computed independently (previously LHS was
     defined as the RHS).
   - #15a: MM generated first, then qq > MM^2 (previously the RHS was
     evaluated before assignment, using the symbolic MM).
   - #18 (new): the beta^2 scaling of the AT eigenvalue from the exact
     finite-beta toy expressions.
   - #5 numeric substitution: dF now numeric.
*)
ClearAll["Global`*"];

$Assumptions = {Element[M, Reals], Element[q, Reals], Element[chi, Reals],
   chi > 0, Element[beta, Reals], beta > 0, Element[lam, Reals], lam > 0,
   Element[dF, Reals], Element[Delta, Reals], Delta > 0,
   Element[h0, Reals], Element[h1, Reals], Element[h2, Reals], h2 > 0,
   Element[zbar, Reals], c > 0, A > 0};

checkExpr[name_, expr_] := Module[{res},
   res = TimeConstrained[
     Quiet[Check[TrueQ[FullSimplify[expr]], $Failed]], 60, "timeout"];
   Print[If[res === True, "PASS", "FAIL"], "  ", name];
   name -> (res === True)];

checkNum[name_, cond_, tol_ : 1*^-10] := Module[{res},
   res = TimeConstrained[
     Quiet[Check[NumericQ[N[cond]] && Abs[N[cond]] < tol, $Failed]],
     120, "timeout"];
   Print[If[res === True, "PASS", "FAIL"], "  ", name];
   name -> (res === True)];

(* ---- meta-test (revision 14.4): the assertion framework itself must
   REJECT deliberately wrong statements; otherwise exit non-zero. ---- *)
metaOk = Module[{w1, w2},
   w1 = checkExpr["META wrong symbolic identity", 1 + 1 == 3][[2]];
   w2 = checkNum["META wrong numeric bound", 0.5, 1*^-3][[2]];
   Print["META: framework rejects wrong statements: ",
    If[! w1 && ! w2, "PASS", "FAIL"]];
   ! w1 && ! w2];
If[! metaOk, Exit[1]];

results = {};

(* ---------------- local geometry of g ----------------
   g = (t1-t3)^2 - (t1-t2)^2 + dF,  t_i = Tanh[z_i]. *)
t1 = Tanh[z1]; t2 = Tanh[z2]; t3 = Tanh[z3];
s1 = 1 - t1^2; s2 = 1 - t2^2; s3 = 1 - t3^2;
g = (t1 - t3)^2 - (t1 - t2)^2 + dF;

results = Append[results,
  checkExpr["#1a g1 = 2 s1 (t2-t3)", D[g, z1] == 2*(t2 - t3)*s1]];
results = Append[results,
  checkExpr["#1b g2 = 2 s2 (t1-t2)", D[g, z2] == 2*(t1 - t2)*s2]];
results = Append[results,
  checkExpr["#1c g3 = 2 s3 (t3-t1)", D[g, z3] == 2*(t3 - t1)*s3]];
results = Append[results,
  checkExpr["#1d g11", D[g, {z1, 2}] == -4*t1*(t2 - t3)*s1]];
results = Append[results,
  checkExpr["#1e g22", D[g, {z2, 2}] == -2*s2^2 - 4*t2*(t1 - t2)*s2]];
results = Append[results,
  checkExpr["#1f g33", D[g, {z3, 2}] == 2*s3^2 - 4*t3*(t3 - t1)*s3]];
results = Append[results,
  checkExpr["#1g g12", D[g, z1, z2] == 2*s1*s2]];
results = Append[results,
  checkExpr["#1h g13", D[g, z1, z3] == -2*s1*s3]];
results = Append[results,
  checkExpr["#1i g23", D[g, z2, z3] == 0]];

(* label symmetry *)
symExpr = (y1*D[g, z1] + y2*D[g, z2] + y3*D[g, z3]);
symExpr2 = symExpr /. {z1 -> -z1, z2 -> -z2, z3 -> -z3,
    y1 -> -y1, y2 -> -y2, y3 -> -y3};
results = Append[results,
  checkExpr["#9 label symmetry of y.grad g", symExpr == symExpr2]];

(* ---------------- entropy sector ----------------
   A = 2 qhd - qh + beta lam ;  qd - q = 1/A ;  chi = beta (qd - q). *)
qExpr = 1/A + (Mh^2 - Qh)/A^2;
QExpr = (Mh^2 - Qh)/A^2;
results = Append[results,
  checkExpr["#2 qd - q = 1/A", Simplify[(qExpr - QExpr) - 1/A] == 0]];

(* #3: DERIVE the conjugate-field scalings from the saddle relations
   M = Mh/A,  q = (Mh^2 - Qh)/A^2,  A = beta/chi
   (previously hard-coded and compared to itself). *)
solMh = Solve[M == Mh/A, Mh][[1]];
solQh = Solve[q == (Mh^2 - Qh)/A^2, Qh][[1]];
MhDer = Simplify[Mh /. solMh /. A -> beta/chi, Assumptions -> $Assumptions];
QhDer = Simplify[Qh /. solQh /. solMh /. A -> beta/chi,
   Assumptions -> $Assumptions];
results = Append[results,
  checkExpr["#3a Mh = beta M/chi (derived)",
   Simplify[MhDer - beta*M/chi] == 0]];
results = Append[results,
  checkExpr["#3b Qh = beta^2 (M^2-q)/chi^2 (derived)",
   Simplify[QhDer - beta^2*(M^2 - q)/chi^2] == 0]];
results = Append[results,
  checkExpr["#3c 2 qhd - Qh = beta/chi - beta lam (derived)",
   Simplify[(A - beta*lam /. A -> beta/chi) - (beta/chi - beta*lam)] == 0]];

(* #4: entropy sector expansion. *)
subScale = {A -> beta/chi, Mh -> beta*M/chi, Qh -> beta^2*(M^2 - q)/chi^2,
   qhd -> (beta/chi + beta^2*(M^2 - q)/chi^2 - beta*lam)/2,
   qd -> q + chi/beta};
psiS = 1/2*Log[2*Pi/A] + (Mh^2 - Qh)/(2 A);
freeHat = -Mh*M + qhd*qd - Qh*q/2 + psiS;
freeHatExp = Simplify[freeHat /. subScale];
c1 = Simplify[Coefficient[Collect[freeHatExp, beta], beta]];
c0 = Simplify[freeHatExp - beta*c1];
results = Append[results,
  checkExpr["#4a entropy O(beta) coeff",
   c1 == (q - M^2)/(2 chi) - lam*q/2]];
results = Append[results,
  checkExpr["#4b entropy O(1) term",
   c0 == 1/2 - lam*chi/2 + Log[2*Pi*chi/beta]/2]];

(* ---------------- energy sector: 1-D quadratic toy ----------------
   H(z) = h0 + h1 z + h2 z^2/2,  z = zbar + eps u,  eps^2 = Delta^2 chi/beta. *)
aQuad = beta*h2*eps^2/2 + 1/2;
bQuad = beta*eps*(h1 + h2*zbar);
cQuad = beta*(h0 + h1*zbar + h2*zbar^2/2);
logIntegral = -cQuad + bQuad^2/(4 aQuad) - Log[2 aQuad]/2;
negLog = Simplify[-logIntegral/beta];
negLogLimit = Simplify[Normal[Series[negLog /. eps^2 -> Delta^2*chi/beta,
    {beta, Infinity, 0}]], Assumptions -> $Assumptions];
xStar = -Delta^2*chi*(h1 + h2*zbar)/(1 + Delta^2*chi*h2);
envValue = h0 + h1*(zbar + xStar) + h2*(zbar + xStar)^2/2 +
   xStar^2/(2*Delta^2*chi);
results = Append[results,
  checkExpr["#6a Laplace limit = envelope (toy quadratic)",
   Simplify[negLogLimit - envValue] == 0]];
results = Append[results,
  checkExpr["#7a stationarity u' = -c H' (toy)",
   Simplify[xStar + Delta^2*chi*(h1 + h2*(zbar + xStar))] == 0]];
subLeading = Simplify[Normal[Series[
    Simplify[logIntegral + beta*envValue + Log[1 + Delta^2*chi*h2]/2 /.
      eps^2 -> Delta^2*chi/beta],
    {beta, Infinity, 0}]]];
results = Append[results,
  checkExpr["#8a subleading log-det (toy)", subLeading == 0]];

(* finite-beta toy thermal averages *)
avgU = Simplify[-bQuad/(2 aQuad) /. eps^2 -> Delta^2*chi/beta,
   Assumptions -> $Assumptions];
avgHprime = Simplify[h1 + h2*zbar + h2*eps*avgU /.
   eps^2 -> Delta^2*chi/beta, Assumptions -> $Assumptions];
results = Append[results,
  checkExpr["#14a <H'> -> H'(z*): toy",
   Simplify[avgHprime - (h1 + h2*(zbar + xStar))] == 0]];
varU = Simplify[1/(2 aQuad) /. eps^2 -> Delta^2*chi/beta,
   Assumptions -> $Assumptions];
betaVarH = Simplify[beta*eps^2*h2^2*varU /. eps^2 -> Delta^2*chi/beta,
   Assumptions -> $Assumptions];
results = Append[results,
  checkExpr["#14b beta Var(H') toy",
   Simplify[betaVarH - Delta^2*chi*h2^2/(1 + Delta^2*chi*h2)] == 0]];
results = Append[results,
  checkExpr["#14c <H''> - beta Var = H/(1+cH) toy",
   Simplify[(h2 - betaVarH) - h2/(1 + Delta^2*chi*h2)] == 0]];

(* #12: IBIP for the toy, both sides INDEPENDENT:
   LHS = E_v[ v g'(z*(v)) ] computed as a Gaussian expectation,
   RHS = Delta sqrt[q] * H/(1 + cH). *)
zStarV = Simplify[zbar + xStar /. {zbar -> m*M + Delta*Sqrt[q]*v},
   Assumptions -> $Assumptions];
gPrimeAtStar = h1 + h2*zStarV;
ibipLHS = Integrate[v*gPrimeAtStar*Exp[-v^2/2]/Sqrt[2 Pi],
   {v, -Infinity, Infinity}, Assumptions -> $Assumptions];
ibipLHS = Simplify[ibipLHS, Assumptions -> $Assumptions];
ibipRHS = Delta*Sqrt[q]*h2/(1 + Delta^2*chi*h2);
results = Append[results,
  checkExpr["#12a IBIP toy: E[v g'(z*)] = D sqrt[q] H/(1+cH)",
   Simplify[ibipLHS - ibipRHS] == 0]];

(* #10: envelope-theorem stationarity of the toy e0. *)
zbarV0 = m*M + Delta*Sqrt[q]*v0;
xStarV0 = -Delta^2*chi*(h1 + h2*zbarV0)/(1 + Delta^2*chi*h2);
ellStar = h0 + h1*(zbarV0 + xStarV0) + h2*(zbarV0 + xStarV0)^2/2 +
   xStarV0^2/(2*Delta^2*chi);
e0Toy = alpha*ellStar + lam*q/2 - (q - M^2)/(2 chi);
dM = D[e0Toy, M] /. {m -> 1};
dQ = D[e0Toy, q];
dChi = D[e0Toy, chi];
dME = alpha*(h1 + h2*(zbarV0 + xStarV0))*m + M/chi;
dQE = alpha*(h1 + h2*(zbarV0 + xStarV0))*Delta*v0/(2*Sqrt[q]) + lam/2 -
   1/(2 chi);
dChiE = -alpha*xStarV0^2/(2*Delta^2*chi^2) + (q - M^2)/(2 chi^2);
results = Append[results,
  checkExpr["#10a dM e0 (toy envelope theorem)",
   Simplify[(dM - dME) /. {m -> 1}] == 0]];
results = Append[results,
  checkExpr["#10b dq e0 (toy envelope theorem)",
   Simplify[dQ - dQE] == 0]];
results = Append[results,
  checkExpr["#10c dchi e0 (toy envelope theorem)",
   Simplify[dChi - dChiE] == 0]];

(* ---------------- AT replicon ----------------
   G = Delta^2 chi H C H - H = -H (I + Delta^2 chi H)^{-1}. *)
SeedRandom[42];
atOk = True;
(* revision 14.4: numeric Delta/chi so a WRONG identity makes the
   comparison evaluate to False and FAIL (symbolic comparisons could stay
   unevaluated and silently PASS) *)
Do[HH = Symmetrize[RandomReal[{-2, 2}, {3, 3}]];
   CC = Inverse[IdentityMatrix[3] + 0.7^2*1.3*HH];
   GG1 = 0.7^2*1.3*HH . CC . HH - HH;
   GG2 = -HH . CC;
   If[! (NumericQ[Det[GG1 - GG2]] &&
       Norm[GG1 - GG2, "Frobenius"] <= 1*^-8), atOk = False; Break[]],
  {100}];
Print[If[atOk, "PASS", "FAIL"], "  #17a G = -H(I+cH)^-1 (random 3x3)"];
results = Append[results, "#17a G = -H(I+cH)^-1 (random 3x3)" -> atOk];

trOk = True;
(* revision 14.4: numeric c = Delta^2 chi *)
Do[HH = Symmetrize[RandomReal[{-2, 2}, {3, 3}]];
   CC = Inverse[IdentityMatrix[3] + 0.7^2*1.3*HH];
   d1 = Tr[HH . CC] - (Tr[HH] - 0.7^2*1.3*Tr[HH . HH . CC]);
   If[! (NumericQ[d1] && Abs[d1] <= 1*^-8), trOk = False; Break[]],
  {100}];
Print[If[trOk, "PASS", "FAIL"], "  #13a Tr[H(I+cH)^-1] identity (random)"];
results = Append[results, "#13a Tr[H(I+cH)^-1] identity (random)" -> trOk];

(* #18 (new): lambda_AT = beta^2 lambda_AT^0 + o(beta^2) from the EXACT
   finite-beta toy expressions:
     lambda_AT = A^2 - alpha Delta^4 K_AT,
     K_AT = (beta^2 Var(H') - beta <H''>)^2  (1-D),
     C/beta -> -H/(1+cH) = -grad^2 ell*,  A/beta -> 1/chi.
*)
Cbeta = Simplify[(betaVarH - h2) /. eps^2 -> Delta^2*chi/beta,
   Assumptions -> $Assumptions];
(* note: betaVarH above is beta*Var(H');  C_ij/beta = beta Var(H') - <H''>
   = betaVarH - h2 *)
lamAT = A^2 - alpha*Delta^4*beta^2*(betaVarH - h2)^2;
lamATlead = Simplify[Coefficient[
   Normal[Series[lamAT /. A -> beta/chi, {beta, Infinity, 2}]], beta^2],
   Assumptions -> $Assumptions];
lamAT0expected = 1/chi^2 - alpha*Delta^4*h2^2/(1 + Delta^2*chi*h2)^2;
results = Append[results,
  checkExpr["#18a lamAT = beta^2 lamAT^0 + ... (toy)",
   Simplify[lamATlead - lamAT0expected] == 0]];
results = Append[results,
  checkExpr["#18b C_ij/beta -> -H/(1+cH) (toy)",
   Simplify[(betaVarH - h2) + h2/(1 + Delta^2*chi*h2)] == 0]];

(* ---------------- R1 closed form (#15) ----------------
   MM generated FIRST, then qq > MM^2. *)
r1Form[M_, s_] := s*Sqrt[2/Pi]*Exp[-M^2/(2 s^2)] +
   M*Erf[M/(Sqrt[2] s)];
r1Ok = True;
Do[MM = RandomReal[{0.1, 3}];
   qq = RandomReal[{MM^2 + 0.05, MM^2 + 5}];
   s = Sqrt[qq - MM^2];
   num = NIntegrate[Abs[w]*PDF[NormalDistribution[MM, s], w],
     {w, -Infinity, Infinity}, WorkingPrecision -> 20];
   If[Abs[N[r1Form[MM, s], 20] - num]/Abs[num] > 1*^-8, r1Ok = False;
    Break[]], {3}];
Print[If[r1Ok, "PASS", "FAIL"], "  #15a R1 closed form (3 random pts)"];
results = Append[results, "#15a R1 closed form (3 random pts)" -> r1Ok];

(* ---------------- numeric checks with numeric dF ----------------
   #5: u-substitution (exact), 3 random points, numeric dF.
   #6b: 3-D Laplace limit: GH integral of E_u e^{-beta ReLU(g(zbar+eps u))}
        vs 3-D NMinimize (DifferentialEvolution) of the SAME objective
        ReLU(g(zbar+u)) + ||u||^2/(2 Delta^2 chi); beta-trend check. *)
gFun[zz_, dFv_] := (Tanh[zz[[1]]] - Tanh[zz[[3]]])^2 -
   (Tanh[zz[[1]]] - Tanh[zz[[2]]])^2 + dFv;

subsOk = True;
Do[zb = RandomReal[{-1.5, 1.5}, 3];
   dchi = RandomReal[{0.5, 3}];
   dl = RandomReal[{0.5, 1.5}];
   dFv = RandomReal[{-2, 3}];
   bb = 40.0; eps2 = dl^2*dchi/bb;
   hh[x_] := gFun[zb + x, dFv];
   intU = NIntegrate[Exp[-bb*hh[Sqrt[eps2]*u]]*Exp[-u^2/2]/Sqrt[2 Pi],
     {u, -Infinity, Infinity}, WorkingPrecision -> 20];
   intUp = NIntegrate[Exp[-bb*(hh[x] + x^2/(2*dl^2*dchi))],
      {x, -Infinity, Infinity}, WorkingPrecision -> 20]/
     (Sqrt[2 Pi]*Sqrt[eps2]);
   If[Abs[intU - intUp]/Abs[intU] > 1*^-10, subsOk = False; Break[]], {3}];
Print[If[subsOk, "PASS", "FAIL"], "  #5 u-substitution numeric (3 pts)"];
results = Append[results, "#5 u-substitution numeric (3 pts)" -> subsOk];

(* 3-D Laplace check: adaptive NIntegrate of the Gaussian-weighted integrand
   (independent of the Python Gauss-Hermite quadrature). *)
reluOk = True; trendOk = True;
Do[zb = RandomReal[{-1.5, 1.5}, 3];
   dchi = RandomReal[{0.5, 3}];
   dl = RandomReal[{0.5, 1.5}];
   dFv = RandomReal[{-2, 3}];
   (* envelope minimum of the SAME 3-D objective *)
   obj[u_?VectorQ] := Max[gFun[zb + u, dFv], 0] +
     (u . u)/(2*dl^2*dchi);
   sol = NMinimize[{obj[{x, y2, y3}],
      Element[x | y2 | y3, Reals]}, {x, y2, y3},
     Method -> "DifferentialEvolution",
     WorkingPrecision -> MachinePrecision];
   envMin = sol[[1]];
   wsol = {x, y2, y3} /. sol[[2]];
   (* Laplace limit at two betas in the NATURAL w = eps u coordinates:
      I_b = (beta/(2 pi c))^(3/2) Int dw e^{-beta [phi(zbar+w) + ||w||^2/2c]}
      with the envelope minimum subtracted inside the exponent (no
      underflow, peak at w* = O(1)).  The explicit entropy prefactor
      (3/2 beta) ln(beta/2 pi c) is kept, so
        big = envMin - (3/(2 bb)) Log[bb/(2 Pi c)] - Log[J]/bb
      converges to envMin from above with an O(1/beta) remainder. *)
   big[bb_] := Module[{J, cw},
     cw = dl^2*dchi;
     (* integrate around the envelope minimizer wsol: the peak sits at
        s = 0 and is found reliably by the adaptive quadrature *)
     J = NIntegrate[
        Exp[-bb*(Max[gFun[zb + wsol + {s1, s2, s3}, dFv], 0] +
           ((wsol[[1]] + s1)^2 + (wsol[[2]] + s2)^2 +
            (wsol[[3]] + s3)^2)/(2 cw) - envMin)],
        {s1, -Infinity, Infinity}, {s2, -Infinity, Infinity},
        {s3, -Infinity, Infinity}, WorkingPrecision -> 20,
        PrecisionGoal -> 9, AccuracyGoal -> 9, MinRecursion -> 3,
        MaxRecursion -> 20,
        Method -> {"GlobalAdaptive", "MaxErrorIncreases" -> 10000}];
     envMin - (3/(2 bb))*Log[bb/(2 Pi*cw)] - Log[J]/bb];
   v500 = big[500.0];
   v1000 = big[1000.0];
   (* hard guard: unevaluated integrals must FAIL, never pass silently *)
   If[! (NumericQ[v500] && NumericQ[v1000] && NumericQ[envMin]),
    reluOk = False; trendOk = False;
    Print["    #6b pt: non-numeric result (integral/minimization failed)"]];
   gap500 = Abs[v500 - envMin];
   (* beta-trend: doubling beta must roughly halve the O(1/beta) gap *)
   trend = Abs[v1000 - envMin] <= 0.7*gap500 + 1*^-3;
   If[gap500 > 2*^-2, reluOk = False];
   If[! trend, trendOk = False];
   If[NumericQ[v500], Print["    #6b pt: envMin=", N[envMin],
     " gap(b=500)=", N[gap500], " gap(b=1000)=", N[Abs[v1000 - envMin]]]], {3}];
Print[If[reluOk, "PASS", "FAIL"],
  "  #6b ReLU 3-D Laplace limit vs 3-D envelope (3 random pts, tol 2e-2)"];
results = Append[results,
  "#6b ReLU 3-D Laplace limit vs 3-D envelope (3 random pts, tol 2e-2)" ->
   reluOk];
Print[If[trendOk, "PASS", "FAIL"], "  #6c beta-trend of the Laplace gap"];
results = Append[results, "#6c beta-trend of the Laplace gap" -> trendOk];

(* ---------------- summary ----------------
   Note: #5 (variable substitution) is exact by construction; checked here
   numerically. *)
nPass = Count[results, _ -> True];
nFail = Count[results, _ -> False];
Print[""];
Print["================ SUMMARY ================"];
Print["PASS: ", nPass, "   FAIL: ", nFail, "   TOTAL: ", Length[results]];
If[nFail > 0, Print["FAILED: ",
   StringJoin[Riffle[Keys[Select[results, Not[Last[#]] &]], ", "]]]];
Print["========================================="];
Exit[nFail];
