```mermaid
flowchart TB
  classDef keep fill:#e8f5e9,stroke:#2e7d32,color:#111
  classDef drop fill:#f5f5f5,stroke:#9e9e9e,color:#333
  A["312 rows"]:::keep
  B["Analysis set<br/>276 rows"]:::keep
  X1["Missing cholesterol, copper, triglycerides or platelets<br/>excluded: 36 rows"]:::drop
  A --> B
  A -.-> X1
```
