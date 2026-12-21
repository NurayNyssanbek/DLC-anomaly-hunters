"""Render tagged notebook cells (code + output + execution counter) to numbered PNG screenshots.
Usage: python render_screenshots.py <out_dir> nb1.ipynb nb2.ipynb ...
"""
import subprocess, sys, re
from pathlib import Path
from playwright.sync_api import sync_playwright

FIGS = {
    "figA1": "Fig_A1_Task1_label_distribution_per_day",
    "figA2": "Fig_A2_Task1_duplicates_and_conflicting_labels",
    "figA3": "Fig_A3_Task1_issues_per_day_and_per_label",
    "figA4": "Fig_A4_Task1_final_audit_table",
    "figA5": "Fig_A5_Task2_redundant_columns_and_Destination_Port_effect",
    "figA6": "Fig_A6_Task2_row_counts_before_and_after_deduplication",
    "figA7": "Fig_A7_Task2_split_sizes_and_label_counts",
    "figA8": "Fig_A8_Task2_preprocessing_pipeline_fit_on_train",
    "figA9": "Fig_A9_Task2_overlap_check_between_splits",
    # Person 2 (Task 3 and Task 6); Person 3 uses figA12-figA19 for Tasks 4-5
    "figA10": "Fig_A10_Task3_logreg_hyperparameter_search",
    "figA11": "Fig_A11_Task3_hgb_hyperparameter_search",
    "figA17": "Fig_A17_Task5_test_metric_table_all_models",
    "figA18": "Fig_A18_Task5_confusion_matrix_best_model",
    "figA19": "Fig_A19_Task5_recall_per_attack_label",
    "figA20": "Fig_A20_Task6_naive_pipeline_code",
    "figA21": "Fig_A21_Task6_test_rows_with_copy_in_train",
    "figA22": "Fig_A22_Task6_naive_vs_clean_metrics",
}

out = Path(sys.argv[1]); out.mkdir(parents=True, exist_ok=True)
htmls = []
for nb in sys.argv[2:]:
    subprocess.run(["jupyter", "nbconvert", "--to", "html", "--template", "lab", nb,
                    "--output-dir", str(out / "_html")], check=True, capture_output=True)
    htmls.append(out / "_html" / (Path(nb).stem + ".html"))

with sync_playwright() as p:
    b = p.chromium.launch()
    page = b.new_page(viewport={"width": 1400, "height": 900}, device_scale_factor=2)
    for h in htmls:
        page.goto(h.resolve().as_uri())
        page.add_style_tag(content="body{background:white} .jp-Cell{padding:8px 12px !important}"
                                   " .jp-OutputArea-output pre{white-space:pre-wrap !important; word-break:break-word}")
        for tag, name in FIGS.items():
            loc = page.locator(f".celltag_{tag}")
            if loc.count():
                loc.first.screenshot(path=str(out / f"{name}.png"))
                print("saved", name)
    b.close()
