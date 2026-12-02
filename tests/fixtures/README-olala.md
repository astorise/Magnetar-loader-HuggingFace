# Olala mini Mamba-3 metadata fixtures

`olala-mini-config.json` is the byte-exact configuration at the immutable
`b40f8165ee2254c18601220e19842600c6d91794` revision of
`OVHaiLLM/Olala-v1.0-mini-7A1B`. Its SHA-256 is
`f2668c0a369eeb2285e21edb46dd6307c32d55aaaefa985a1abf0eeb73dbd8e3`.

`olala-mamba3-header.json` is copied from `Magnetar-component-Olala` and
contains names, shapes and storage dtypes of all 319 Mamba-3 mixer tensors.
The source header's SHA-256 is
`81df2fdc92cc4faa6c66b9786d2103045c6b466a575b31f97151d64f653882f5`.
No weight bytes or source offsets are included.

These fixtures validate a partial mapping only; they do not establish
checkpoint authenticity, full-model execution, BF16 arithmetic or GPU support.
