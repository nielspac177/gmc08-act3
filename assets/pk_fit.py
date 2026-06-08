#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
gmc08_act3 - Ajuste de curvas y sistemas sobredimensionados en perfilado PK
Modelo: cinetica de primer orden (1 compartimento, bolo IV)  C(t) = C0 * exp(-k t)

Compara:
  (A) Linealizacion + minimos cuadrados lineales (sistema sobredimensionado A x = b)
      resuelto por ecuaciones normales y por QR.
  (B) Minimos cuadrados NO lineales (Levenberg-Marquardt) sobre el modelo original.

Genera figuras y un JSON con resultados para el sitio web.
"""
import json, numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from scipy.optimize import curve_fit

OUT = "/sessions/amazing-nifty-tesla/mnt/Algebra Lineal y Multilineal/gmc08_act3_sitio/assets"
rng = np.random.default_rng(20260608)

# ---------------------------------------------------------------
# 1) Datos sinteticos con parametros VERDADEROS conocidos (para verificar)
#    Escenario: candidato F@T-217 en cribado, dosis IV bolo D = 500 mg.
# ---------------------------------------------------------------
C0_true = 100.0     # mg/L  (concentracion plasmatica extrapolada a t=0)
k_true  = 0.35      # 1/h   (constante de eliminacion)
D       = 500.0     # mg    (dosis administrada)
sigma_rel = 0.08    # ruido proporcional 8% (heterocedastico, realista en bioanalitica)

t = np.array([0.25,0.5,1.0,1.5,2.0,3.0,4.0,6.0,8.0,10.0,12.0])  # h (n=11 > 2 incognitas)
C_clean = C0_true*np.exp(-k_true*t)
noise = rng.normal(0.0, sigma_rel*C_clean)
C = np.maximum(C_clean + noise, 0.05)   # medidas (no negativas)
n = len(t)

# ---------------------------------------------------------------
# 2) METODO A: sistema sobredimensionado por linealizacion
#    ln C = ln C0 - k t   ->   A x = b,  x = [ln C0, k]^T
#    A = [1, -t],  b = ln C    (n x 2, n>2 => sobredimensionado)
# ---------------------------------------------------------------
y = np.log(C)
A = np.column_stack([np.ones(n), -t])           # n x 2
b = y

# 2a) Ecuaciones normales  (A^T A) x = A^T b
ATA = A.T @ A
ATb = A.T @ b
x_normal = np.linalg.solve(ATA, ATb)
condATA = np.linalg.cond(ATA)
condA   = np.linalg.cond(A)

# 2b) Factorizacion QR  (mas estable):  R x = Q^T b
Q, R = np.linalg.qr(A)
x_qr = np.linalg.solve(R, Q.T @ b)

lnC0_lin, k_lin = x_qr
C0_lin = np.exp(lnC0_lin)

# residuos en escala log y coef. de determinacion (escala log)
res_log = b - A @ x_qr
SS_res_log = float(res_log @ res_log)
SS_tot_log = float(np.sum((b-b.mean())**2))
R2_log = 1 - SS_res_log/SS_tot_log

# ---------------------------------------------------------------
# 3) METODO B: minimos cuadrados NO lineales (Levenberg-Marquardt)
#    min sum (C_i - C0 e^{-k t_i})^2   sobre la escala ORIGINAL
# ---------------------------------------------------------------
def model(t, C0, k):
    return C0*np.exp(-k*t)

p0 = [C0_lin, k_lin]                  # arranque desde la solucion lineal
popt, pcov = curve_fit(model, t, C, p0=p0, maxfev=10000)
C0_nl, k_nl = popt
perr = np.sqrt(np.diag(pcov))        # errores estandar asintoticos
res_nl = C - model(t, *popt)
SS_res = float(res_nl @ res_nl)
SS_tot = float(np.sum((C-C.mean())**2))
R2_nl = 1 - SS_res/SS_tot
RMSE_nl = float(np.sqrt(SS_res/n))

# ---------------------------------------------------------------
# 4) Parametros farmacocineticos derivados (a partir del ajuste no lineal)
# ---------------------------------------------------------------
def pk_params(C0, k, D):
    t_half = np.log(2)/k                 # h
    AUC = C0/k                           # mg*h/L  (AUC 0->inf)
    Vd = D/C0                            # L
    CL = k*Vd                            # L/h
    return t_half, AUC, Vd, CL

th_nl, AUC_nl, Vd_nl, CL_nl = pk_params(C0_nl, k_nl, D)
th_tr, AUC_tr, Vd_tr, CL_tr = pk_params(C0_true, k_true, D)

# ---------------------------------------------------------------
# 5) FIGURAS
# ---------------------------------------------------------------
COL = {"data":"#0f766e","nl":"#b91c1c","lin":"#2563eb","true":"#64748b","grid":"#e2e8f0"}
tt = np.linspace(0, 12.5, 300)

# Fig 1: ajuste en escala lineal
fig, ax = plt.subplots(figsize=(7.2,4.6), dpi=130)
ax.scatter(t, C, s=46, color=COL["data"], zorder=5, label="Medidas (n=11)", edgecolor="white", linewidth=1)
ax.plot(tt, model(tt,*popt), color=COL["nl"], lw=2.4, label=f"MC no lineal  $C_0$={C0_nl:.1f}, k={k_nl:.3f}")
ax.plot(tt, model(tt,C0_lin,k_lin), color=COL["lin"], lw=1.8, ls="--", label=f"MC lineal (log)  $C_0$={C0_lin:.1f}, k={k_lin:.3f}")
ax.set_xlabel("Tiempo  t  (h)"); ax.set_ylabel("Concentracion plasmatica  C(t)  (mg/L)")
ax.set_title("Ajuste del perfil concentracion-tiempo (candidato F@T-217)")
ax.grid(True, color=COL["grid"]); ax.legend(frameon=False, fontsize=9)
fig.tight_layout(); fig.savefig(f"{OUT}/fig1_ajuste_lineal.png"); plt.close(fig)

# Fig 2: escala semilog (la linealizacion se ve recta)
fig, ax = plt.subplots(figsize=(7.2,4.6), dpi=130)
ax.scatter(t, C, s=46, color=COL["data"], zorder=5, label="Medidas", edgecolor="white", linewidth=1)
ax.plot(tt, model(tt,*popt), color=COL["nl"], lw=2.4, label="MC no lineal")
ax.plot(tt, model(tt,C0_lin,k_lin), color=COL["lin"], lw=1.8, ls="--", label="MC lineal (log)")
ax.set_yscale("log")
ax.set_xlabel("Tiempo  t  (h)"); ax.set_ylabel("C(t)  (mg/L, escala log)")
ax.set_title("Escala semilogaritmica: la cinetica de primer orden es lineal")
ax.grid(True, which="both", color=COL["grid"]); ax.legend(frameon=False, fontsize=9)
fig.tight_layout(); fig.savefig(f"{OUT}/fig2_semilog.png"); plt.close(fig)

# Fig 3: residuos del ajuste no lineal
fig, ax = plt.subplots(figsize=(7.2,3.8), dpi=130)
ax.axhline(0, color=COL["true"], lw=1)
ax.stem(t, res_nl, linefmt=COL["nl"], markerfmt="o", basefmt=" ")
ax.set_xlabel("Tiempo  t  (h)"); ax.set_ylabel("Residuo  C - $\\hat{C}$  (mg/L)")
ax.set_title(f"Residuos del ajuste no lineal  (RMSE = {RMSE_nl:.2f} mg/L)")
ax.grid(True, color=COL["grid"])
fig.tight_layout(); fig.savefig(f"{OUT}/fig3_residuos.png"); plt.close(fig)

# ---------------------------------------------------------------
# 6) Resultados -> JSON  (para incrustar valores exactos en el sitio)
# ---------------------------------------------------------------
results = {
  "datos": {"t": t.tolist(), "C": [round(v,2) for v in C.tolist()],
            "D_mg": D, "sigma_rel": sigma_rel, "n": n},
  "verdaderos": {"C0": C0_true, "k": k_true,
                 "t_half": round(th_tr,3), "AUC": round(AUC_tr,2),
                 "Vd": round(Vd_tr,2), "CL": round(CL_tr,3)},
  "lineal": {"C0": round(C0_lin,3), "k": round(k_lin,4),
             "R2_log": round(R2_log,4),
             "cond_A": round(condA,2), "cond_ATA": round(condATA,2),
             "x_normal": [round(v,5) for v in x_normal.tolist()],
             "x_qr": [round(v,5) for v in x_qr.tolist()]},
  "no_lineal": {"C0": round(C0_nl,3), "k": round(k_nl,4),
                "se_C0": round(perr[0],3), "se_k": round(perr[1],4),
                "R2": round(R2_nl,4), "RMSE": round(RMSE_nl,3),
                "t_half": round(th_nl,3), "AUC": round(AUC_nl,2),
                "Vd": round(Vd_nl,2), "CL": round(CL_nl,3)},
  "errores_rel_%": {
     "k_lineal": round(100*abs(k_lin-k_true)/k_true,2),
     "k_no_lineal": round(100*abs(k_nl-k_true)/k_true,2),
     "C0_lineal": round(100*abs(C0_lin-C0_true)/C0_true,2),
     "C0_no_lineal": round(100*abs(C0_nl-C0_true)/C0_true,2),
  }
}
with open(f"{OUT}/resultados.json","w") as f:
    json.dump(results, f, indent=2, ensure_ascii=False)

# ---------------------------------------------------------------
# 7) Salida por consola (verificacion)
# ---------------------------------------------------------------
print("=== VERIFICACION DE RECUPERACION DE PARAMETROS ===")
print(f"Verdaderos:   C0={C0_true:.2f}  k={k_true:.3f}")
print(f"MC lineal:    C0={C0_lin:.2f}  k={k_lin:.4f}   (cond(A)={condA:.2f}, cond(ATA)={condATA:.2f}, R2_log={R2_log:.4f})")
print(f"  ecuaciones normales x={x_normal}")
print(f"  QR               x={x_qr}")
print(f"MC no lineal: C0={C0_nl:.2f}  k={k_nl:.4f}   (R2={R2_nl:.4f}, RMSE={RMSE_nl:.2f}, SE_k={perr[1]:.4f})")
print(f"Error rel k:  lineal={results['errores_rel_%']['k_lineal']}%  no_lineal={results['errores_rel_%']['k_no_lineal']}%")
print(f"PK (no lineal): t1/2={th_nl:.2f} h  AUC={AUC_nl:.1f}  Vd={Vd_nl:.1f} L  CL={CL_nl:.2f} L/h")
print("Figuras y resultados.json escritos en assets/")
