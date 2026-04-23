from core.data_loader import load_entities

entities = load_entities()
print(f"Loaded {len(entities)} entities")
print("types:", sorted({e["entity_type"] for e in entities}))
for e in entities[:2]:
    print(f"  - {e['entity_id']}  ({e['entity_type']})  {e['name']}")