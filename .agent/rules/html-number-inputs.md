---
trigger: always_on
---

# HTML5 NumberInput & Numeric Input Constraint Rule

To prevent browser-side `stepMismatch` validation failures on form submission (e.g., `"Please enter a valid value. The two nearest valid values are 1.91 and 2.01."`):

1. **Never pair a fine `min` with a coarser `step`** in Django `forms.NumberInput` widgets or HTML `<input type="number">` tags (for example, NEVER combine `min="0.01"` with `step="0.1"` or `step="0.05"`).
2. **Enforce step alignment mathematically**:
   - Whenever `min` is specified and `step != "any"`, require `Decimal(min) % Decimal(step) == 0`.
   - Every model default (`initial`) and every symbol preset in `config/settings.yaml` (`symbol_settings`) MUST satisfy `min <= val <= max` and `(Decimal(val) - step_base) % Decimal(step) == 0`, where `step_base = Decimal(min)` if `min` is set else `Decimal("0")`.
   - On float inputs for price points, SL/TP distances, slippage, or percentages where positive values like `0.01`, `0.25`, `1.5`, `2.0`, `50.0`, `250.0` may be entered, use `step="0.01"` (or `step="any"`) rather than `step="0.1"`.
3. **Keep Bulk Edit `fieldSteps` synced**: Update `fieldSteps` in `templates/trading/account_list.html` alongside `trading/forms.py`.
4. **Verify**: Always run `python -m unittest tests/test_form_widgets.py` after editing any form widget, model numeric default, YAML symbol preset, or template `<input type="number">`.
