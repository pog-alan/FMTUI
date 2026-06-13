"""Vision-driven exoskeleton prediction-control closed-loop dev/demo harness.

Pipeline (all stages swappable via bus.py contracts):
  Source -> SignalSynth -> Predictor -> AssistController -> ExoSim -> Renderer
See vision_exo_dev_harness_design.md for the design rationale.
"""
