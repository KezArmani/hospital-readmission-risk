T1 to T7 test inputs, readmission-ds-v1.2-final (threshold 0.16), package update 19 Dec 2026 (display fields, rounding rule, team input rule)

T1_happy_path.json                     expected: ok true, probability 0.1044, class 0, threshold 0.16
                                       display_text: "Estimated 30-day readmission risk: 10.4%. Below the follow-up
                                       threshold (16%). Average for all discharges: 11.4%."
T2_missing_diag_1.json                 expected: ok false, missing field diag_1
T3_out_of_scope_disposition_11.json    expected: ok false, expired or hospice message
T4_wrong_type_number_inpatient.json    expected: ok false, must be a number
T5_required_fields_only.json           expected: ok true (defaults applied), probability 0.1098, risk 11.0%
D1_above_threshold_display.json        expected: ok true, class 1, risk 35.8%, decision "At or above the follow-up
                                       threshold (16%): consider for follow-up."
D2_near_threshold_rounding.json        expected: ok true, class 0, risk 15.9% (rounded down below the threshold),
                                       decision "Below the follow-up threshold (16%)."
T6 (in the app)                        change threshold in model_config.json; the app shows the new value, no code change
T7 (in the app)                        the disclaimer and the decision line are visible next to the risk (one decimal)

Model check: python predict.py <file.json>   (run from DS_handoff_v1.2_final)
