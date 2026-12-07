"""Shared names for the exploratory LeRF analysis scripts."""

METHODS = ("grad_cam", "guided_backprop", "integrated_gradients", "saliency")
SHORT = {"grad_cam": "GC", "guided_backprop": "GB", "integrated_gradients": "IG", "saliency": "Sal"}
FILLS = {"counterfactual": "counterfactual (original fill)", "actual-s1": "actual (watermark fill)"}
METRICS = {"morf": "lower", "lerf": "higher", "combined": "higher"}
COLORS = {"grad_cam": "#d62728", "guided_backprop": "#1f77b4", "integrated_gradients": "#2ca02c",
          "saliency": "#9467bd"}
