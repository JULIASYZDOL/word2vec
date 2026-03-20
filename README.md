# word2vec
Implementation of the core training loop of word2vec in pure NumPy (skip-gram + negative sampling).

Text dataset:
```text
The king and the queen ruled the kingdom with wisdom and grace.
The prince and the princess lived in the royal palace.
The knight served the king and protected the kingdom.
The dragon lived in the mountains far from the kingdom.
The wizard cast spells and advised the queen.
The king rode a horse through the forest near the kingdom.
The queen wore a golden crown and a beautiful gown.
The knight fought the dragon to protect the princess.
The wizard and the knight were friends in the royal court.
The prince wanted to become a brave knight someday.
```

Example output:
```text
Vocab size : 47
Pairs/epoch: 390
Embed dim  : 30
Negatives  : 5
Epochs     : 200

Epoch   20 | lr=0.02263 | avg loss=2.6323
Epoch   40 | lr=0.02013 | avg loss=2.5069
Epoch   60 | lr=0.01763 | avg loss=2.3678
Epoch   80 | lr=0.01512 | avg loss=2.2217
Epoch  100 | lr=0.01263 | avg loss=2.0749
Epoch  120 | lr=0.01013 | avg loss=1.9931
Epoch  140 | lr=0.00763 | avg loss=1.8983
Epoch  160 | lr=0.00512 | avg loss=1.8718
Epoch  180 | lr=0.00262 | avg loss=1.8269
Epoch  200 | lr=0.00013 | avg loss=1.8078

Nearest neighbours
  king       → advised(0.86), horse(0.85), wore(0.84), beautiful(0.84)
  knight     → beautiful(0.82), were(0.68), friends(0.68), brave(0.66)
  dragon     → princess(0.81), from(0.80), royal(0.77), near(0.77)
  queen      → protected(0.85), rode(0.85), with(0.80), golden(0.79)
  wizard     → cast(0.85), with(0.82), spells(0.78), protected(0.76)
```