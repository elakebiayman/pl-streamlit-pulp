import streamlit as st
import pulp
import numpy as np
import matplotlib.pyplot as plt

st.set_page_config(page_title="Résolution PL - Graphique & PuLP", layout="wide")
st.title("Résolution d'un Programme Linéaire (Approche Graphique & PuLP)")

# --- Barre latérale : Paramètres (pré-remplis avec l'exemple du cours) ---
st.sidebar.header("1. Fonction Objectif")
sens = st.sidebar.selectbox("Type d'optimisation", ["Maximiser", "Minimiser"])
c1 = st.sidebar.number_input("Coefficient de x1", value=100.0)
c2 = st.sidebar.number_input("Coefficient de x2", value=200.0)

st.sidebar.header("2. Contraintes")
nb_contraintes = st.sidebar.number_input(
    "Nombre de contraintes", min_value=1, max_value=10, value=3, step=1
)

defauts = [
    (4.0, 3.0, "<=", 240.0),
    (2.0, 1.0, "<=", 100.0),
    (0.0, 1.0, "<=", 60.0),
]

contraintes = []
for i in range(int(nb_contraintes)):
    st.sidebar.markdown(f"**Contrainte {i + 1}**")
    col1, col2, col3, col4 = st.sidebar.columns([2, 2, 2, 2])
    d_a1, d_a2, d_op, d_b = defauts[i] if i < len(defauts) else (1.0, 1.0, "<=", 50.0)

    a1 = col1.number_input("a1", value=d_a1, key=f"a1_{i}")
    a2 = col2.number_input("a2", value=d_a2, key=f"a2_{i}")
    op = col3.selectbox(
        "Op", ["<=", ">=", "="], index=["<=", ">=", "="].index(d_op), key=f"op_{i}"
    )
    b = col4.number_input("b", value=d_b, key=f"b_{i}")
    contraintes.append((a1, a2, op, b))

# --- Résolution avec PuLP (compatible toutes versions + Windows / Streamlit Cloud) ---
sense_pulp = pulp.LpMaximize if sens == "Maximiser" else pulp.LpMinimize
prob = pulp.LpProblem("Exemple_Cours", sense_pulp)

creer = prob.add_variable if hasattr(prob, "add_variable") else pulp.LpVariable
x1 = creer("x1", lowBound=0)
x2 = creer("x2", lowBound=0)

prob += c1 * x1 + c2 * x2, "Z"

for idx, (a1, a2, op, b) in enumerate(contraintes):
    if op == "<=":
        prob += a1 * x1 + a2 * x2 <= b, f"C{idx + 1}"
    elif op == ">=":
        prob += a1 * x1 + a2 * x2 >= b, f"C{idx + 1}"
    else:
        prob += a1 * x1 + a2 * x2 == b, f"C{idx + 1}"

# Choix automatique d'un solveur disponible (HiGHS prioritaire, sinon CBC, sinon défaut)
status_ret = None
resolu = False
for nom_solveur in ("HiGHS", "PULP_CBC_CMD"):
    if hasattr(pulp, nom_solveur):
        try:
            status_ret = prob.solve(getattr(pulp, nom_solveur)(msg=False))
            resolu = True
            break
        except Exception:
            continue

if not resolu:
    solvers = pulp.listSolvers(onlyAvailable=True) if hasattr(pulp, "listSolvers") else []
    if solvers:
        status_ret = prob.solve(pulp.getSolver(solvers[0], msg=False))
    else:
        status_ret = prob.solve()

# Extraction sécurisée des résultats (compatible LpSolveStats)
x1_val = getattr(x1, "varValue", None)
x2_val = getattr(x2, "varValue", None)
if x1_val is None and hasattr(pulp, "value"):
    x1_val = pulp.value(x1)
if x2_val is None and hasattr(pulp, "value"):
    x2_val = pulp.value(x2)

raw_status = getattr(prob, "status", status_ret)
if raw_status is None:
    raw_status = status_ret

if hasattr(raw_status, "status"):
    statut = str(raw_status.status)
elif isinstance(raw_status, int):
    statut = {1: "Optimal", 0: "Not Solved", -1: "Infeasible", -2: "Unbounded", -3: "Undefined"}.get(raw_status, str(raw_status))
else:
    statut = str(raw_status)

statut_lower = statut.lower()
est_invalide = any(mot in statut_lower for mot in ("infeasible", "unbounded", "not solved", "undefined", "error"))
est_optimal = (x1_val is not None) and (x2_val is not None) and (not est_invalide)

if est_optimal:
    try:
        z_opt = float(pulp.value(prob.objective))
    except Exception:
        z_opt = float(c1 * float(x1_val) + c2 * float(x2_val))
else:
    z_opt = None
# --- Affichage des résultats ---
col_res, col_graph = st.columns([1, 1.5])

with col_res:
    st.subheader("Résultats (PuLP)")
    st.write(f"**Statut :** {'Optimal' if est_optimal else statut}")

    if est_optimal:
        st.success(f"**Z* = {z_opt:.2f}**")
        st.info(f"**x1* = {float(x1_val):.2f}** | **x2* = {float(x2_val):.2f}**")
    else:
        st.error("Aucune solution optimale trouvée (problème infaisable ou non borné).")

# --- Approche Graphique ---
with col_graph:
    st.subheader("Approche Graphique")

    bornes = [100.0]
    if est_optimal:
        bornes.extend([float(x1_val) * 1.5, float(x2_val) * 1.5])
    for a1, a2, op, b in contraintes:
        if a1 > 0 and b > 0:
            bornes.append((b / a1) * 1.2)
        if a2 > 0 and b > 0:
            bornes.append((b / a2) * 1.2)
    max_val = max(bornes)

    x_vals = np.linspace(0, max_val, 400)
    X1, X2 = np.meshgrid(np.linspace(0, max_val, 300), np.linspace(0, max_val, 300))
    region_admissible = np.ones_like(X1, dtype=bool)

    fig, ax = plt.subplots(figsize=(7, 5))

    for idx, (a1, a2, op, b) in enumerate(contraintes):
        label = f"C{idx + 1}: {a1}x1 + {a2}x2 {op} {b}"
        if a2 != 0:
            y_vals = (b - a1 * x_vals) / a2
            ax.plot(x_vals, y_vals, label=label)
        elif a1 != 0:
            ax.axvline(x=b / a1, label=label, color=f"C{idx % 10}")

        if op == "<=":
            region_admissible &= (a1 * X1 + a2 * X2 <= b + 1e-5)
        elif op == ">=":
            region_admissible &= (a1 * X1 + a2 * X2 >= b - 1e-5)
        else:
            region_admissible &= np.isclose(a1 * X1 + a2 * X2, b, atol=max_val * 0.02)

    ax.imshow(
        region_admissible.astype(int),
        extent=(0, max_val, 0, max_val),
        origin="lower",
        cmap="Greys",
        alpha=0.2,
    )

    if est_optimal:
        if c2 != 0:
            ax.plot(
                x_vals,
                (z_opt - c1 * x_vals) / c2,
                "r--",
                alpha=0.7,
                label=f"Z* = {z_opt:.1f}",
            )
        elif c1 != 0:
            ax.axvline(
                x=z_opt / c1,
                color="r",
                linestyle="--",
                alpha=0.7,
                label=f"Z* = {z_opt:.1f}",
            )
        ax.scatter(
            [float(x1_val)],
            [float(x2_val)],
            color="red",
            s=100,
            zorder=5,
            label=f"Optimum ({float(x1_val):.1f}, {float(x2_val):.1f})",
        )

    ax.set_xlim(0, max_val)
    ax.set_ylim(0, max_val)
    ax.set_xlabel("x1")
    ax.set_ylabel("x2")
    ax.grid(True, linestyle="--", alpha=0.6)
    ax.legend(loc="upper right", fontsize="small")
    st.pyplot(fig)