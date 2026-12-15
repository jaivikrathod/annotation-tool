"""The AI-assisted annotation engine behind Smart Select.

Layering, so the model can be swapped without touching the API or frontend:

- ``base``       engine-agnostic prompt/candidate types and the engine contract
- ``sam_engine`` the Segment Anything (SAM / MobileSAM / SAM 2) implementation
- ``manager``    loads one engine once, serialises inference, reports status

A future text-prompted detector ("find every pregnancy test") would produce
``BoxPrompt`` values and feed them through the same engine, so the annotation
side never needs to change.
"""
