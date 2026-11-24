import numpy as np
import pandas as pd

from fraudshift.baseline import _make_pipeline
from fraudshift.scoring import linear_explanations


def test_linear_contributions_reconstruct_logits_without_fit_or_labels_at_explanation_time():
    frame = pd.DataFrame({'amount': np.arange(80, dtype=float), 'category': ['a', 'b'] * 40})
    model, _, _ = _make_pipeline(frame, list(frame), 13, 3, 1, 10, 200, .001)
    model.fit(frame, np.array([0, 1] * 40))
    before = model.named_steps['classifier'].coef_.copy()
    explanations = linear_explanations(frame.iloc[:3], model, list(frame), top=4)
    # Native sparse dot/intercept accumulation is float32; the explanation sums
    # contributions in a different order. Verify at float32 numerical precision.
    np.testing.assert_allclose([e['logit'] for e in explanations], model.decision_function(frame.iloc[:3]), rtol=1e-6, atol=1e-7)
    np.testing.assert_array_equal(before, model.named_steps['classifier'].coef_)
    assert explanations[0]['top_features'] and 'not causes' in explanations[0]['note']
