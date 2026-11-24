# surrogate_v0_ablation_stage2: per dataset (gcos / R^2)

| config | breast_cancer | spambase | magic | covtype_binary |
|---|---|---|---|---|
| `default` | 0.999 / 0.9994 | 0.999 / 0.9994 | 0.965 / 0.9955 | 0.880 / 0.9358 |
| `depth=3|width=64|activation=silu|lr=0.003|max_epochs=600` | 0.999 / 0.9995 | 0.999 / 0.9994 | 0.980 / 0.9977 | 0.907 / 0.9522 |
| `depth=3|width=64|activation=silu|lr=0.01|max_epochs=600` | 1.000 / 0.9995 | 0.999 / 0.9994 | 0.983 / 0.9981 | 0.903 / 0.9523 |
| `depth=3|width=64|activation=gelu|lr=0.003|max_epochs=600` | 0.999 / 0.9993 | 0.999 / 0.9991 | 0.982 / 0.9978 | 0.902 / 0.9502 |
| `depth=3|width=64|activation=gelu|lr=0.01|max_epochs=600` | 0.999 / 0.9994 | 0.999 / 0.9989 | 0.984 / 0.9982 | 0.896 / 0.9485 |
| `depth=3|width=128|activation=silu|lr=0.003|max_epochs=600` | 1.000 / 0.9995 | 0.999 / 0.9994 | 0.983 / 0.9982 | 0.916 / 0.9580 |
| `depth=3|width=128|activation=silu|lr=0.01|max_epochs=600` | 1.000 / 0.9996 | 0.999 / 0.9994 | 0.985 / 0.9985 | 0.911 / 0.9578 |
| `depth=3|width=128|activation=gelu|lr=0.003|max_epochs=600` | 0.999 / 0.9993 | 0.999 / 0.9990 | 0.984 / 0.9982 | 0.912 / 0.9556 |
| `depth=3|width=128|activation=gelu|lr=0.01|max_epochs=600` | 0.999 / 0.9993 | 0.999 / 0.9989 | 0.986 / 0.9984 | 0.906 / 0.9556 |
| `depth=4|width=64|activation=silu|lr=0.003|max_epochs=600` | 0.999 / 0.9995 | 0.999 / 0.9994 | 0.980 / 0.9978 | 0.908 / 0.9528 |
| `depth=4|width=64|activation=silu|lr=0.01|max_epochs=600` | 1.000 / 0.9995 | 0.999 / 0.9994 | 0.984 / 0.9982 | 0.903 / 0.9521 |
| `depth=4|width=64|activation=gelu|lr=0.003|max_epochs=600` | 0.999 / 0.9993 | 0.999 / 0.9991 | 0.982 / 0.9979 | 0.903 / 0.9501 |
| `depth=4|width=64|activation=gelu|lr=0.01|max_epochs=600` | 0.999 / 0.9994 | 0.999 / 0.9989 | 0.985 / 0.9983 | 0.897 / 0.9495 |
| `depth=4|width=128|activation=silu|lr=0.003|max_epochs=600` | 1.000 / 0.9996 | 0.999 / 0.9995 | 0.984 / 0.9983 | 0.917 / 0.9589 |
| `depth=4|width=128|activation=silu|lr=0.01|max_epochs=600` | 1.000 / 0.9996 | 0.999 / 0.9994 | 0.987 / 0.9986 | 0.910 / 0.9572 |
| `depth=4|width=128|activation=gelu|lr=0.003|max_epochs=600` | 0.999 / 0.9993 | 0.999 / 0.9990 | 0.986 / 0.9983 | 0.914 / 0.9567 |
| `depth=4|width=128|activation=gelu|lr=0.01|max_epochs=600` | 0.999 / 0.9993 | 0.999 / 0.9989 | 0.987 / 0.9985 | 0.905 / 0.9549 |
