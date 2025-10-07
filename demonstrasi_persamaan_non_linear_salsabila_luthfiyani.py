import math, numpy as np, pandas as pd

# Fungsi sistem persamaan
def f(vec):
    x, y = vec
    return np.array([
        x**2 + x*y - 10,
        y + 3*x*y**2 - 57
    ], dtype=float)

# Fungsi iterasi tetap (g1A, g2A) karena NIMx = 0
def g1A(y):
    val = math.sqrt(y*y + 40)
    return (-y + val) / 2.0

def g2A(x):
    if abs(x) < 1e-12:
        return 3.0
    val = math.sqrt(1 + 684.0*x)
    return (-1.0 + val) / (6.0*x)

# Metode Titik Tetap (Jacobi)
def fixed_point_jacobi(x0, y0, tol=1e-6, maxiter=500):
    x, y = x0, y0
    history = []
    for k in range(maxiter):
        x_new = g1A(y)
        y_new = g2A(x)
        dx, dy = abs(x_new - x), abs(y_new - y)
        normF = np.linalg.norm(f([x_new, y_new]))
        history.append((k, x_new, y_new, dx, dy, normF))
        x, y = x_new, y_new
        if max(dx, dy) < tol:
            return np.array([x, y]), history
    return np.array([x, y]), history

# Metode Titik Tetap (Seidel)
def fixed_point_seidel(x0, y0, tol=1e-6, maxiter=500):
    x, y = x0, y0
    history = []
    for k in range(maxiter):
        x_new = g1A(y)
        y_new = g2A(x_new)
        dx = abs(x_new - x)
        dy = abs(y_new - y)
        normF = np.linalg.norm(f([x_new, y_new]))
        history.append((k, x_new, y_new, dx, dy, normF))
        x, y = x_new, y_new
        if max(dx, dy) < tol:
            return np.array([x, y]), history
    return np.array([x, y]), history

# Metode Newton-Raphson Sistem Nonlinear
def newton_system(x0, y0, tol=1e-6, maxiter=100):
    xy = np.array([x0, y0], dtype=float)
    history = []
    for k in range(maxiter):
        J = np.array([
            [2*xy[0] + xy[1], xy[0]],
            [3*xy[1]**2, 1 + 6*xy[0]*xy[1]]
        ], dtype=float)
        F = f(xy)
        try:
            s = np.linalg.solve(J, -F)
        except np.linalg.LinAlgError:
            break
        xy_new = xy + s
        dx, dy = abs(xy_new[0] - xy[0]), abs(xy_new[1] - xy[1])
        normF = np.linalg.norm(F)
        history.append((k, xy_new[0], xy_new[1], dx, dy, normF))
        xy = xy_new
        if max(dx, dy) < tol or normF < tol:
            return xy, history
    return xy, history

# Metode Secant/ Broyden (Quasi-Newton)
def broyden(x0, y0, tol=1e-6, maxiter=200):
    n = 2
    x = np.array([x0, y0], dtype=float)
    B = np.eye(n)
    fx = f(x)
    history = [(0, x[0], x[1], 0.0, 0.0, np.linalg.norm(fx))]
    for k in range(1, maxiter + 1):
        try:
            s = np.linalg.solve(B, -fx)
        except np.linalg.LinAlgError:
            B = np.eye(n)
            s = np.linalg.solve(B, -fx)
        x_new = x + s
        fx_new = f(x_new)
        y = fx_new - fx
        s_col = s.reshape((n, 1))
        y_col = y.reshape((n, 1))
        denom = (s_col.T.dot(s_col)).item() 
        if abs(denom) > 1e-16:
            B = B + (y_col - B.dot(s_col)).dot(s_col.T) / denom
        dx, dy = abs(x_new[0] - x[0]), abs(x_new[1] - x[1])
        normF = np.linalg.norm(fx_new)
        history.append((k, x_new[0], x_new[1], dx, dy, normF))
        x, fx = x_new, fx_new
        if max(dx, dy) < tol or normF < tol:
            return x, history
    return x, history

# Eksekusi metode, dengan nilai tebakan X0 = 1.5, Y0 = 3.5, toleransi 1e-6
x0, y0 = 1.5, 3.5
tol = 1e-6

sol_jacobi, hist_jacobi = fixed_point_jacobi(x0, y0, tol=tol)
sol_seidel, hist_seidel = fixed_point_seidel(x0, y0, tol=tol)
sol_newton, hist_newton = newton_system(x0, y0, tol=tol)
sol_broyden, hist_broyden = broyden(x0, y0, tol=tol)

# Hasil iterasi terakhir
def tail_history(hist, n=8):
    if len(hist) == 0:
        return pd.DataFrame()
    cols = ['iterasi', 'x', 'y', 'deltaX', 'deltaY', 'normF']
    df = pd.DataFrame(hist, columns=cols)
    return df.tail(n).reset_index(drop=True)

df_jacobi = tail_history(hist_jacobi, n=12)
df_seidel = tail_history(hist_seidel, n=12)
df_newton = tail_history(hist_newton, n=12)
df_broyden = tail_history(hist_broyden, n=12)

# -------------------------------
# Ringkasan hasil
# -------------------------------
results = {
    "Jacobi_fixed_point": (sol_jacobi, len(hist_jacobi)),
    "Seidel_fixed_point": (sol_seidel, len(hist_seidel)),
    "Newton_system": (sol_newton, len(hist_newton)),
    "Broyden_secant": (sol_broyden, len(hist_broyden)),
}

# Hasil Iterasi
print("\nNama: Salsabila Luthfiyani ")
print("NIM : 21120123130060 ")
print("Mata Kuliah/Kelas: Metode Numerik/ B")

print("\n=== HASIL KONVERGENSI ===")
for method, (sol, niter) in results.items():
    print(f"{method:20s} -> sol = {sol}, iter = {niter}")

print("\n===Iterasi Terakhir (Jacobi) ===")
print(df_jacobi)

print("\n===Iterasi Terakhir (Seidel) ===")
print(df_seidel)

print("\n===Iterasi Terakhir (Newton) ===")
print(df_newton)

print("\n===Iterasi Terakhir (Secant) ===")
print(df_broyden)
