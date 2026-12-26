# Articulator

OrcaSlicer plugin that turns a static solid model on the plate into a print-in-place articulated one. The tab opens on the model's numbered parts (its body, limbs and tail). Make a part flexible or rigid, drag the ends of its flexible stretch, choose a joint type and a spacing, and Create puts the articulated model on the plate. Split a stretch, skip or move single joints, draw a part of your own, or scale the model. Joint types: vertical hinge, horizontal hinge and ball joint.

Requires OrcaSlicer 2.5.0 or later. Licensed GPL-3.0-or-later.

Status: not ready to publish. Done inside OrcaSlicer: the owner used an early version on 2026-11-11 to make the vertical hinge's clearance test part, and printed it (the 0.25 mm pair turns); 0.10.0 passed a scripted check of the parts editor in a throwaway OrcaSlicer on 2026-12-23; 0.10.0 was installed into the owner's OrcaSlicer on 2026-12-24 for his own test, with no report yet. Not done: nothing made by 0.10.0 or later has been printed, and the horizontal hinge, the ball joint and round limbs have never been printed.

See [docs/PLUGIN.md](docs/PLUGIN.md) for what it does, how to use it and its limits. The design is in `docs/superpowers/specs/`.

Development checks run from the factory tools: `tools/run_tests.py` (static check and tests) and `tools/package_plugin.py` (wheel).
