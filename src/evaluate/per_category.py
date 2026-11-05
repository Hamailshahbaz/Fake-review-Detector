"""Per-category analysis + "does category help?" test.  (Owner: Member C)

TODO:
- per_category_f1(df, y_pred) : F1 for each product category.
- compare_text_only_vs_category_aware(results_a, results_b) : table of the difference,
  averaged over seeds. This is the MAIN research question of the project.
- Optional: check if the gap is real (e.g. a simple bootstrap or paired test).
"""


def per_category_f1(df, y_pred):
    raise NotImplementedError


def compare_text_only_vs_category_aware(results_text_only, results_category_aware):
    raise NotImplementedError
