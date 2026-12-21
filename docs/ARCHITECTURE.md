# Architecture notes

These notes are for whoever maintains or extends the engine. Day-to-day use is covered in the README.

## Design principles

1. **Folder in, video out.** The only interface for ordinary use is the file system.
2. **One design system.** All creative decisions live in `templates/<name>.yaml`; the code
   only *applies* them. Two products always get the same treatment, adapted to their photos.
3. **Deterministic.** The seed comes from the product folder name: the same photos and
   settings always give the same storyboard, grain and music.
4. **Fail loudly, never ship junk.** Insufficient photos produce an explanation
   (`FAILED.md`); a broken render fails QC and is never published.
5. **No paid services, no unlicensed media.** Segmentation runs locally (ONNX); music is
   either declared and licensed by you, or composed by the software.

## Data flow

```
watcher.watch ─► pipeline.process_product(folder)
                   ├─ analysis.analyse_folder      -> PhotoInfo[] + Prepared[] (graded pixels, alpha)
                   ├─ planner.plan                 -> Storyboard(shots[])
                   ├─ renderer.render_video        -> .work/video.mp4 (+ snapshots, frame stats)
                   ├─ audio.music.choose_music     -> MusicChoice (library | generative | none)
                   ├─ audio.music.prepare_audio    -> .work/music_src.wav
                   ├─ audio.music.mux              -> .work/<product>.mp4 (fades, loudnorm, AAC, branding clips)
                   ├─ qc.run_qc                    -> QCReport
                   └─ publish                      -> output/<product>/<product>.mp4, poster, storyboard, report.json
```

## Key algorithms

**Hero score.** Computed for full-product views:
`0.22·sharpness(rel) + 0.28·silhouette symmetry + 0.25·detail density(rel) + 0.15·framing + 0.10·uncropped`.
Front views win naturally: they are symmetric and feature-rich.

**View type.** A photo counts as a *detail* when the matte touches two or more borders,
covers more than 62 % of the frame, or can't be isolated reliably. Thin supports (stands,
poles) are excluded from the product's bounding box by ignoring narrow rows of the matte.

A full view whose product is under 25 % of the size of the folder's other full views is
reclassified as a detail (a lone button, buckle or label isolated against the product's own
material), framed on that part. Close-up photos are ranked by sharpness, detail density and
the strength of their focal feature, so the best ones fill the template's detail slots.

**Close-ups and colour.** White balance is only taken from a near-neutral background; a
coloured "background" in a close-up is the product itself and is never neutralised. When
the matte is small, exposure is measured on the whole frame. Close-ups are relit towards the
studio tone (into shadow on the dark set, onto the paper colour on the light set), touching
only bright, neutral surfaces connected to the frame edge (walls, floors),
detected on a smoothed copy so textures key evenly. Enclosed bright features (labels, zip
teeth, metal) are untouched.

**Detail regions.** Energy is gradient magnitude plus colour distance from the product's
median colour, box-filtered with a window of about 24 % of product height. A window is
valid if it lies on the product (≥85 % matte) and is mostly product material (≥40 %).
A mild preference for the middle of the product favours pockets and logos over hems.
Non-maximum suppression gives the top four candidates. A macro shot is used only if it
is at least `min_detail_gain` closer than the wide shot without exceeding `max_upscale`.

**Studio choice.** `look.backdrop.mode: auto` applies a contrast rule: if the hero's median
product luminance (linear) is below `light_below` (0.18, roughly mid-grey) the product goes
on the light sweep (warm off-white `#ECE8E1`), otherwise on the dark studio. This follows
common apparel e-commerce practice: dark garments disappear into dark sets, so they are
shot on light grey / off-white. Per-studio overrides in `look.modes` soften the vignette,
shadow and grain on the light set, and fades and dips go to the paper colour, not black.

**Stand removal.** For full views, the product box ignores thin rows and keeps only the
largest contiguous body of the matte (so a stand's base does not extend it). Below 70 % of
the box height, narrow runs (< 4.5 % of product width) near the centre line are the pole
and are removed from the matte, and everything below the box is cleared.

**Compositing.** Mattes are choked slightly and edge colours decontaminated (interior
colour propagated outwards) to remove the old background's fringe. The product layer is
premultiplied and pre-scaled with Lanczos to about 1:1 of its largest on-screen size, so
the per-frame bicubic affine transform never downsamples heavily (no shimmer). The shadow
is the matte transformed at quarter resolution, offset and blurred. The backdrop is
rendered once, 16 % oversized, and cropped with parallax.

**Transitions.** Overlap windows are centred on cut points with smoothstep weights.
`soft_focus` defocuses the outgoing shot while the incoming one sharpens; `dip` darkens
through the middle of the dissolve.

**Finishing.** Vignette, luminance-weighted grain from a pre-computed bank, triangular
dither, then 8-bit quantisation. This, together with x264 `-tune film` and `aq-mode=3`,
keeps dark gradients free of banding.

**Generative score.** Additive soft-saw pads with detuned voices and FFT low-pass that
slowly opens. The chord progression is I add9 → vi11 → IV maj9 → V sus → I maj9, with
changes snapped to picture cuts. It adds a sub swell under the reveal, pentatonic felt-piano
notes on each cut, noise risers into the reveal and the finale, and a synthetic stereo
reverb (FFT convolution) with a gentle tanh glue. The mux stage then normalises loudness
to the target LUFS.

## Extending

| Want to… | Do this |
|---|---|
| New visual style | Copy `templates/cinematic.yaml`, change values, set `template:` |
| New camera move | Add an entry to `camera.wide_moves` / `close_moves` (zoom + pan) |
| New transition type | Add a branch in `renderer.render_frame` and reference it in the template |
| AI photo understanding | Replace or augment `_hero_scores` / `_find_regions` in `analysis.py`; keep the `PhotoInfo` fields |
| Different output format (e.g. 4:5) | Change `video.width/height`; framing is relative to the frame |
| Faster renders | Lower `video.encoder.preset`; rendering scales with CPU cores |
