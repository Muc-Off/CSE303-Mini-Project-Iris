"""Re-creates the files in outputs/ by running every code cell of the notebook.
Usage:  python generate_outputs.py
"""
import json, sys, io, contextlib, os
import matplotlib; matplotlib.use("Agg")
import matplotlib.pyplot as plt
NOTEBOOK = "CSE303_Mini_Project_Iris.ipynb"
nb = json.load(open(NOTEBOOK, encoding="utf-8"))
out = "outputs"
os.makedirs(out + "/figures", exist_ok=True); os.makedirs(out + "/tables", exist_ok=True)
# figure names, keyed by the index of the code cell that draws them
names = {24:"01_class_balance", 28:"02_feature_histograms", 32:"03_petal_scatter",
         48:"04_decision_tree_depth", 71:"05_test_accuracy", 75:"06_confusion_matrices",
         79:"07_confusion_matrix_selected_model"}
state = {"cell": None}
def show(*a, **k):
    n = names.get(state["cell"])
    assert n, f"unexpected figure in cell {state['cell']}"
    plt.savefig(f"{out}/figures/{n}.png", dpi=150, bbox_inches="tight"); plt.close("all")
plt.show = show
g = {"__name__": "__main__"}
log = io.StringIO()
for i, c in enumerate(nb["cells"]):
    if c["cell_type"] != "code": continue
    state["cell"] = i
    src = "".join(c["source"])
    with contextlib.redirect_stdout(log):
        exec(compile(src, f"cell{i}", "exec"), g)
print("all 24 code cells ran without error")
g["results_df"].round(4).to_csv(f"{out}/tables/test_results.csv", index=False)
g["dt_table"].round(4).to_csv(f"{out}/tables/decision_tree_tuning.csv", index=False)
g["rf_table"].round(4).to_csv(f"{out}/tables/random_forest_tuning.csv", index=False)
vr = g["val_results"]
import pandas as pd
pd.DataFrame(vr).round(4).to_csv(f"{out}/tables/validation_f1.csv", index=False)
print("Saved figures and tables in the outputs/ folder")
