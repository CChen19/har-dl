# Checkpoint comparison (test split)

2947 windows from 9 subjects.

| Model | Correct | Accuracy | Most frequent error (count) |
|---|---:|---:|---|
| mlp | 2707 | 91.86% | SITTING → STANDING (107) |
| cnn | 2729 | 92.60% | STANDING → SITTING (91) |
| gru | 2718 | 92.23% | SITTING → STANDING (97) |

| Model A | Model B | Both correct | Only A correct | Only B correct | Both wrong |
|---|---|---:|---:|---:|---:|
| mlp | cnn | 2667 | 40 | 62 | 178 |
| mlp | gru | 2667 | 40 | 51 | 189 |
| cnn | gru | 2695 | 34 | 23 | 195 |
