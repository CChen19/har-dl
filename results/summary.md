| Model | Input | Split | Params | Test acc | Macro-F1 |
|---|---|---|---|---|---|
| svm | 561 features | subject | - | 0.9549 | 0.9540 |
| logreg | 561 features | subject | - | 0.9555 | 0.9554 |
| mlp | raw 128x9 | subject | 724,742 | 0.9186 | 0.9187 |
| cnn | raw 128x9 | subject | 490,054 | 0.9260 | 0.9266 |
| gru | raw 128x9 | subject | 104,838 | 0.9223 | 0.9231 |
| cnn_random_split | raw 128x9 | random | 490,054 | 0.9742 | 0.9760 |
