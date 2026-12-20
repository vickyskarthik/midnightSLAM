# Loop closure: work in progress

This branch adds place recognition across maps (`place_recognition: true`), but it does not yet fire reliably.
What was tried on TUM fr1_room, which revisits its start at 31-38 s and its 7 s view at 39-45 s:

1. **Tracking descriptors.** These are ORB at a fixed scale without orientation, which suits frame-to-frame
   tracking. They drift with viewpoint: median Hamming distance to an old keyframe is 53, against 0 at the latest
   one. Candidate pairs were often wrong (32 s matched 12.5 s).
2. **3D-3D similarity between maps (RANSAC).** It fails, because the maps are 37-60 cm off internally.
3. **Image to 3D map points, then PnP.** Keyframe images are kept, and the later keyframe's invariant ORB features
   are matched against oriented ORB computed at the earlier keyframe's map-point pixels. On true revisits this
   gives 50-135 matches, but only 15-32 pass a fundamental-matrix check, and PnP finds 0-14 inliers at 4 px.

The root cause is sparse keyframes. Each keyframe holds about 100 map points; ORB-SLAM3's typically hold around
1,000. Loop closure needs the tracker to keep far more triangulated points per keyframe first, using oriented,
multi-scale features from the start. After that, the pieces here (`verify_place`, `apply_merge`, `sim3_match`)
can be reused, and a Sim3 pose graph added for loops within a map.
