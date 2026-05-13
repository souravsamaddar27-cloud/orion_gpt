from core.data_loader import load_entities
from core.entity_renderer import render_entity

entities = load_entities()
for e in entities[:3]:
    text = render_entity(e)
    print(f"--- {e['entity_id']}  ({e['entity_type']}) ---")
    print(text)
    print(f"  [length: {len(text)} chars]\n")