| Model | Input | Split | Params | Test acc | Macro-F1 |
|---|---|---|---|---|---|
| svm | 561 features | subject | - | 0.9515 | 0.9504 |
| logreg | 561 features | subject | - | 0.9454 | 0.9455 |
| mlp | raw 128x9 | subject | 724,742 | 0.9145 | 0.9155 |
| cnn | raw 128x9 | subject | 490,054 | 0.9284 | 0.9296 |
| gru | raw 128x9 | subject | 104,838 | 0.9206 | 0.9212 |
| cnn_random_split | raw 128x9 | random | 490,054 | 0.9688 | 0.9709 |
