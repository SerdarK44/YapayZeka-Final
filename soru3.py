# -*- coding: utf-8 -*-
"""
Yapay Zeka Final - Soru 3
Zmin = x1^2 + x2^2 - 3 x1 x2 + 4 x1 - 6 x2 + 5 ,  (x1,x2) in R^2,  baslangic (rand, rand)
Gradyan tabanli (BFGS, gradyan inisi, Newton) ve Genetik Algoritma ile arama.
"""
import sys, json, os
import numpy as np
from scipy.optimize import minimize

SEED = int(sys.argv[1]) if len(sys.argv) > 1 else 5306
OUT = os.path.dirname(os.path.abspath(__file__))
rng = np.random.default_rng(SEED)


def f(x):
    x1, x2 = x
    return x1**2 + x2**2 - 3*x1*x2 + 4*x1 - 6*x2 + 5


def grad(x):
    x1, x2 = x
    return np.array([2*x1 - 3*x2 + 4, 2*x2 - 3*x1 - 6])


H = np.array([[2., -3.], [-3., 2.]])
out = {}

# ---------------------------------------------------------- analitik inceleme
xs = np.linalg.solve(H, [-4., 6.])                 # grad = 0  ->  H x = -b
eig, vec = np.linalg.eigh(H)
out["duragan_nokta"] = xs.round(6).tolist()
out["f_duragan"] = float(f(xs))
out["hessian_ozdegerleri"] = eig.tolist()
print("Duragan nokta (grad=0):", xs, " f =", f(xs))
print("Hessian ozdegerleri:", eig, "-> belirsiz (indefinite) => EYER (saddle) noktasi")
t = np.array([10, 100, 1000.])
print("x1=x2=t boyunca f(t,t) = -t^2 - 2t + 5 :", [f((a, a)) for a in t], "-> -inf (alttan sinirsiz)")

x0 = rng.random(2)                                  # (rand, rand) ~ U(0,1)
out["x0"] = x0.round(6).tolist()
print("\nBaslangic noktasi x0 =", x0, " f(x0) =", f(x0))

# ---------------------------------------------------------- 1) BFGS (quasi-Newton, fminunc benzeri)
r = minimize(f, x0, jac=grad, method="BFGS", options={"maxiter": 1000, "gtol": 1e-6})
out["BFGS"] = {"x": np.asarray(r.x).tolist(), "f": float(r.fun), "nit": int(r.nit),
               "status": int(r.status), "message": str(r.message)}
print("\n[BFGS] x =", r.x, " f =", r.fun, " iter =", r.nit)
print("       status =", r.status, "|", r.message)

# ---------------------------------------------------------- 1b) L-BFGS-B (sinirli gradyan yontemi)
rb = minimize(f, x0, jac=grad, method="L-BFGS-B", bounds=[(-10, 10), (-10, 10)])
out["L-BFGS-B[-10,10]"] = {"x": np.asarray(rb.x).tolist(), "f": float(rb.fun), "nit": int(rb.nit),
                           "status": int(rb.status), "message": str(rb.message)}
print("\n[L-BFGS-B, sinirlar [-10,10]] x =", rb.x, " f =", rb.fun, " iter =", rb.nit)
print("       status =", rb.status, "|", rb.message)

# ---------------------------------------------------------- 2) Sabit adimli gradyan inisi
x = x0.copy(); lr = 0.05; reason = None; fhist = [f(x)]
for k in range(1, 100001):
    g = grad(x)
    if np.linalg.norm(g) < 1e-6:
        reason = f"Durma kriteri: ||grad|| < 1e-6 (duragan nokta) - iter {k}"; break
    x = x - lr * g
    fhist.append(f(x))
    if fhist[-1] < -1e20:
        reason = f"Durma kriteri: f(x) < -1e20 (amac fonksiyonu alt limiti) -> fonksiyon alttan sinirsiz, iter {k}"; break
    if not np.all(np.isfinite(x)):
        reason = f"Durma kriteri: iraksama (overflow) - iter {k}"; break
else:
    reason = "Durma kriteri: maksimum iterasyon sayisi"
out["GD"] = {"x": x.tolist(), "f": float(f(x)), "iter": k, "neden": reason}
print("\n[Gradyan inisi, lr=0.05] x =", x, " f =", f(x))
print("       ", reason)

# ---------------------------------------------------------- 3) Newton (tek adim)
xn = x0 - np.linalg.solve(H, grad(x0))
out["Newton"] = {"x": xn.tolist(), "f": float(f(xn)), "grad_norm": float(np.linalg.norm(grad(xn)))}
print("\n[Newton] 1 adimda x =", xn, " f =", f(xn), " ||grad|| =", np.linalg.norm(grad(xn)),
      "-> eyer noktasina gider (H belirsiz oldugu icin minimum DEGIL)")

# ---------------------------------------------------------- 4) Genetik Algoritma (gercek kodlu)
def ga(lb, ub, pop=60, gens=500, pc=0.9, pm=0.1, elite=2, stall=50, tol=1e-8, seed=SEED):
    R = np.random.default_rng(seed)
    P = R.uniform(lb, ub, size=(pop, 2))
    P[0] = x0                                       # baslangic noktasi populasyonda
    best_hist = []
    for gen in range(1, gens + 1):
        fit = np.array([f(p) for p in P])
        o = np.argsort(fit); P, fit = P[o], fit[o]
        best_hist.append(fit[0])
        if gen > stall and abs(best_hist[-stall] - best_hist[-1]) < tol:
            return P[0], fit[0], gen, (f"Durma kriteri: son {stall} nesilde en iyi uygunluk degisimi "
                                       f"< {tol} (durgunluk / stall)")
        newP = [P[i].copy() for i in range(elite)]
        while len(newP) < pop:
            # turnuva secimi
            a = min(R.integers(0, pop, 3)); b = min(R.integers(0, pop, 3))
            p1, p2 = P[a], P[b]
            if R.random() < pc:                     # aritmetik caprazlama
                w = R.random(); c = w * p1 + (1 - w) * p2
            else:
                c = p1.copy()
            if R.random() < pm:                     # gauss mutasyonu (azalan)
                c = c + R.normal(0, 0.1 * (ub - lb) * (1 - gen / gens), 2)
            newP.append(np.clip(c, lb, ub))
        P = np.array(newP)
    fit = np.array([f(p) for p in P]); i = fit.argmin()
    return P[i], fit[i], gens, "Durma kriteri: maksimum nesil sayisi"


for lb, ub in [(-10., 10.), (-1000., 1000.)]:
    xg, fg, gen, why = ga(lb, ub)
    key = f"GA[{lb:g},{ub:g}]"
    out[key] = {"x": xg.tolist(), "f": float(fg), "nesil": gen, "neden": why}
    print(f"\n[{key}] x = {xg}  f = {fg:.4f}  nesil = {gen}")
    print("       ", why)

json.dump(out, open(os.path.join(OUT, "soru3_sonuc.json"), "w", encoding="utf-8"),
          indent=2, ensure_ascii=False)
