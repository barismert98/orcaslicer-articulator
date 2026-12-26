# Listing draft (local only, not published)

Version 0.10.1. Not ready to publish: see "Before publishing" at the end.

## Card text

Turn a solid model into a print-in-place toy that bends.
Choose which parts flex; the joints are cut for you.

## Description

Articulator cuts a solid model on your plate into links and joins them with hinges, so the result prints as one piece and is designed to move once it comes off the plate. No assembly needed.

**How to use it**

1. Lay the model down flat on the plate and open the **Articulator** tab.
2. Pick the object. The tab shows its numbered parts (body, limbs, tail) with a first plan already made.
3. Make parts flexible or rigid, drag the ends of each flexible stretch, and choose a joint type and spacing per part: vertical hinge (bends side to side), horizontal hinge (swings up and down) or ball joint (tilts and twists). You can also skip or move single joints, split a stretch, draw a part of your own or scale the model up to 300%.
4. Press **Create articulated object**. The result is checked before it reaches the plate: one closed solid, the expected number of separate links and a gap at every joint.
5. Delete or move the original, slice with supports off and print. Free each joint by hand after printing.

**What it needs**

- OrcaSlicer 2.5.0 or later. It installs `numpy` and `manifold3d` when it loads.
- A model that lies flat; a model standing upright is refused.
- A body large enough for the joint: the tab names the smallest one for each type. For example, a vertical hinge needs about 14 x 8 mm and a ball joint 11 x 12.5 mm (width x height). Where the body is too thin, that stretch stays rigid; the model is never thinned to force a joint in.
- Supports off. The joint sizes were worked out for a 0.4 mm nozzle and 0.2 mm layers. The plugin does not read your nozzle or layer settings, so check them yourself. The clearance test part in **Print fit** tells you which joint clearance your printer needs.

**Limits**

- The result lands in the middle of the plate as a new STL object, not on top of the original, and its links are one object.
- Adding the result to the plate automatically works on Windows only. On other systems the tab tells you where the file was saved, and you add it with File > Import.
- Up to 64 joints per model. A plan with many ball joints or horizontal hinges takes several seconds.
- Color paint is not carried over, and surface detail in a strip about 5 mm wide along each cut is replaced by the joint.
- A part that goes round a hole cannot be made flexible.
- The ball joint tilts 20 degrees and twists 20 degrees, but much less when it does both at once.
- Joint clearances and sizes are calculated starting values. Only the vertical hinge's clearance test part has been printed so far.

## Screenshots (up to three, show the result)

1. A printed articulated model in a hand, bent into a curve, with the joints visible. Needs a real print first.
2. OrcaSlicer's 3D view right after Create: the articulated result on the plate next to the original, with the cut lines between the links visible.
3. The tab next to the plate with a model's parts numbered and its joints shown in the 3D view, taken on a real toy model rather than a test shape.

## Before publishing

- The owner prints queue files 17 and 21 and reports on them. Nothing made by 0.10.0 or 0.10.1 has been printed.
- One printed model per joint type: the horizontal hinge, the ball joint and round limbs have never been printed. Or release with the vertical hinge alone and leave the other types out of the listing.
- The owner's report on 0.10.0 in his own OrcaSlicer (installed 2026-12-24, no report yet).
- Screenshot 1 needs a real print; 2 and 3 should come from the owner's OrcaSlicer.
- Run the factory's release check on the final wheel.
